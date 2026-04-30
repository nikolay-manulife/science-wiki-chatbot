#!/usr/bin/env python3
"""
Ingest Wikipedia science articles into ChromaDB for RAG-based Q&A.

Embeddings use HuggingFace sentence-transformers (no Ollama pull required).
Run this BEFORE starting the chatbot UI. With 500 topics expect ~20-40 min.

Usage:
    python ingest.py                                          # all 500 default topics
    python ingest.py --topics "Gravity" "DNA"                 # specific topics
    python ingest.py --embed BAAI/bge-base-en-v1.5            # custom embed model
    python ingest.py --dir ./my_db                            # custom DB directory
    python ingest.py --fresh                                  # wipe DB and re-ingest
"""

import argparse
import os
import sys
from pathlib import Path

import truststore
truststore.inject_into_ssl()  # use macOS/Windows native trust store — handles Zscaler CA

import wikipedia
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ─────────────────────────────────────────────────────────────────────
PERSIST_DIR = str(Path(__file__).parent / "chroma_db")
DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"   # ~440 MB, high quality, HF auto-download

DEFAULT_TOPICS = [
    # ── Physics ──────────────────────────────────────────────────────────────
    "Quantum mechanics", "Quantum entanglement", "Quantum field theory",
    "Quantum computing", "Quantum chromodynamics", "Quantum electrodynamics",
    "Wave–particle duality", "Schrödinger equation", "Uncertainty principle",
    "Superposition principle", "General relativity", "Special relativity",
    "Spacetime", "Gravitational wave", "Black hole", "Neutron star",
    "White dwarf", "Dark matter", "Dark energy", "Standard Model",
    "Higgs boson", "String theory", "Supersymmetry", "Thermodynamics",
    "Entropy", "Statistical mechanics", "Heat transfer",
    "Newton's laws of motion", "Classical mechanics", "Fluid dynamics",
    "Turbulence", "Electromagnetism", "Electromagnetic radiation",
    "Maxwell's equations", "Photoelectric effect", "Nuclear physics",
    "Nuclear fission", "Nuclear fusion", "Radioactive decay",
    "Particle physics", "Neutrino", "Antimatter", "Plasma (physics)",
    "Superconductivity", "Superfluidity", "Laser", "Optics", "Gravity",
    "Atom", "Electron", "Proton", "Neutron", "Photon", "Bohr model",
    "Pauli exclusion principle", "Wave function", "Spin (physics)",
    "Magnetic field", "Electric field", "Semiconductor", "Transistor",
    "Solar cell", "Chaos theory", "Time dilation", "Mass–energy equivalence",
    "Cosmic ray", "X-ray", "Gamma ray", "Infrared", "Ultraviolet",
    "Radio wave", "Microwave", "Speed of light", "Absolute zero",
    "Bose–Einstein condensate", "Fermi–Dirac statistics", "Phonon",
    "Quark", "Lepton", "Boson", "Fermion", "Weak interaction",
    "Strong interaction", "Grand Unified Theory", "Electroweak interaction",
    "Casimir effect", "Hawking radiation", "Penrose process",
    "Quantum tunnelling", "Quantum decoherence", "Many-worlds interpretation",
    # ── Chemistry ────────────────────────────────────────────────────────────
    "Periodic table", "Chemical bond", "Covalent bond", "Ionic bond",
    "Hydrogen bond", "Electronegativity", "Chemical reaction",
    "Acid–base reaction", "Redox", "Organic chemistry", "Carbon",
    "Hydrocarbon", "Benzene", "Polymer", "Enzyme", "Catalyst",
    "Chemical equilibrium", "Gibbs free energy", "Thermochemistry",
    "Electrochemistry", "Electrolysis", "Noble gas", "Transition metal",
    "Isotope", "Radiocarbon dating", "Chromatography", "Spectroscopy",
    "Mass spectrometry", "Nuclear magnetic resonance spectroscopy",
    "Plastic", "Alcohol", "PH", "Titration", "Osmosis", "Diffusion",
    "Ideal gas law", "Solubility", "Crystal structure", "Alloy",
    "Corrosion", "Ozone", "Greenhouse gas", "Nitrogen cycle",
    "Water cycle", "Carbon cycle", "Combustion", "Distillation",
    "Fermentation", "Soap", "Amino acid", "Lipid", "Carbohydrate",
    "Adenosine triphosphate", "Photosynthesis", "Cellular respiration",
    "Fluorine", "Chlorine", "Silicon", "Iron", "Copper", "Gold",
    "Nitrogen", "Oxygen", "Hydrogen", "Helium", "Uranium", "Plutonium",
    "Fullerene", "Graphene", "Nanotube", "Zeolite", "Ionic liquid",
    "Colloid", "Emulsion", "Surface tension", "Viscosity",
    # ── Biology ──────────────────────────────────────────────────────────────
    "DNA", "RNA", "Gene", "Genome", "Chromosome", "Cell (biology)",
    "Cell membrane", "Mitochondrion", "Ribosome", "Cell nucleus",
    "Cell division", "Mitosis", "Meiosis", "Evolution",
    "Natural selection", "Genetic drift", "Mutation", "CRISPR",
    "Genetic engineering", "Cloning", "Stem cell", "Immune system",
    "Antibody", "Vaccine", "Virus", "Bacteria", "Fungus", "Archaea",
    "Eukaryote", "Prokaryote", "Taxonomy (biology)", "Phylogenetics",
    "Ecology", "Food web", "Biodiversity", "Endangered species",
    "Extinction", "Symbiosis", "Parasitism", "Nervous system", "Neuron",
    "Human brain", "Synapse", "Hormone", "Endocrine system",
    "Circulatory system", "Heart", "Lung", "Kidney", "Liver",
    "Digestive system", "Skeletal muscle", "Human skin", "Human eye",
    "Ear", "Blood", "Hemoglobin", "Homeostasis", "Metabolism",
    "Animal migration", "Hibernation", "Circadian rhythm", "Epigenetics",
    "Proteomics", "Bioinformatics", "Antibiotic", "Microbiome",
    "Prion", "Plasmid", "Transposon", "Horizontal gene transfer",
    "Endosymbiont theory", "Cell signaling", "Apoptosis",
    "Cancer (biology)", "Telomere", "Histone", "Gene expression",
    "Transcription factor", "Protein folding", "Enzyme kinetics",
    "Photoreceptor cell", "Muscle contraction", "Action potential",
    "Blood–brain barrier", "Lymphatic system", "Spleen",
    "Bone marrow", "Thymus", "Insulin", "Glucagon", "Cortisol",
    "Adrenaline", "Testosterone", "Estrogen", "Oxytocin",
    # ── Earth & Environmental Science ────────────────────────────────────────
    "Plate tectonics", "Earthquake", "Volcano", "Tsunami",
    "Mountain formation", "Rock cycle", "Mineral", "Fossil",
    "Paleontology", "Geologic time scale", "Ice age", "Glaciology",
    "Ocean", "Tide", "Ocean current", "Coral reef", "Deep sea",
    "Atmosphere of Earth", "Weather", "Climate change", "Global warming",
    "El Niño", "Hurricane", "Tornado", "Lightning", "Soil",
    "Groundwater", "River", "Wetland", "Desert", "Rainforest",
    "Deforestation", "Pollution", "Ozone depletion", "Acid rain",
    "Renewable energy", "Solar energy", "Wind power", "Hydroelectricity",
    "Fossil fuel", "Petroleum", "Coal", "Natural gas", "Nuclear power",
    "Geothermal energy", "Seismology", "Volcanology", "Climatology",
    "Oceanography", "Atmospheric science", "Hydrology", "Biogeography",
    "Stratigraphy", "Petrology", "Mineralogy", "Crystallography",
    "Geochemistry", "Geophysics", "Permafrost", "Sea level rise",
    "Carbon footprint", "Biodegradation", "Eutrophication",
    "Soil erosion", "Desertification", "Water scarcity",
    "Noise pollution", "Light pollution", "Plastic pollution",
    # ── Astronomy & Space ────────────────────────────────────────────────────
    "Big Bang", "Universe", "Galaxy", "Milky Way", "Star formation",
    "Stellar evolution", "Supernova", "Pulsar", "Quasar",
    "Solar System", "Sun", "Planet", "Mars", "Jupiter", "Saturn",
    "Neptune", "Moon", "Comet", "Asteroid", "Meteorite", "Exoplanet",
    "Habitable zone", "Space exploration",
    "International Space Station", "Hubble Space Telescope",
    "Cosmic microwave background", "Cosmic inflation",
    "Gravitational lensing", "Binary star", "Brown dwarf", "Nebula",
    "Globular cluster", "Astronaut", "Rocket", "Satellite",
    "Mars rover", "James Webb Space Telescope", "Parallax",
    "Redshift", "Cosmic distance ladder", "Variable star",
    "Cepheid variable", "Solar flare", "Solar wind", "Magnetosphere",
    "Aurora", "Van Allen radiation belt", "Kuiper belt", "Oort cloud",
    "Pluto", "Dwarf planet", "Trans-Neptunian object",
    "Black hole thermodynamics", "Accretion disk", "Jet (astrophysics)",
    # ── Mathematics ──────────────────────────────────────────────────────────
    "Calculus", "Differential equation", "Linear algebra", "Statistics",
    "Probability theory", "Number theory", "Topology", "Fractal",
    "Graph theory", "Fourier transform", "Prime number",
    "Mathematical proof", "Algorithm", "Cryptography",
    "Information theory", "Game theory", "Set theory", "Complex number",
    "Euler's formula", "Pi", "Fibonacci sequence", "Golden ratio",
    "Matrix (mathematics)", "Bayesian inference", "Markov chain",
    "Monte Carlo method", "Boolean algebra", "Abstract algebra",
    "Group theory", "Differential geometry", "Tensor",
    "Stochastic process", "Chaos theory", "Computational complexity theory",
    # ── Medicine & Health ────────────────────────────────────────────────────
    "Cancer", "Diabetes", "Cardiovascular disease", "Hypertension",
    "Alzheimer's disease", "Parkinson's disease", "HIV/AIDS", "Malaria",
    "Tuberculosis", "COVID-19", "Influenza", "Surgery", "Anesthesia",
    "Chemotherapy", "Immunotherapy", "Gene therapy",
    "Organ transplantation", "Blood transfusion", "Medical imaging",
    "Magnetic resonance imaging", "CT scan", "Ultrasound",
    "Radiation therapy", "Pharmacology", "Drug discovery",
    "Clinical trial", "Epidemiology", "Public health", "Nutrition",
    "Vitamin", "Mental health", "Depression (mood)", "Anxiety disorder",
    "Autism spectrum disorder", "Schizophrenia", "Sleep",
    "Pain", "Inflammation", "Allergy", "Autoimmune disease",
    "Osteoporosis", "Antibiotic resistance", "Sepsis", "Stroke",
    "Asthma", "Chronic obstructive pulmonary disease",
    "Kidney disease", "Liver disease", "Obesity", "Malnutrition",
    "Vaccine-preventable disease", "Zoonosis", "Pandemic",
    "Probiotic", "Stem cell therapy", "Prosthetics",
    # ── Neuroscience & Psychology ────────────────────────────────────────────
    "Neuroscience", "Memory", "Learning", "Consciousness",
    "Perception", "Cognitive psychology", "Neuroplasticity",
    "Dopamine", "Serotonin", "Visual perception", "Hearing",
    "Olfaction", "Language", "Emotion", "Intelligence",
    "Sleep and memory", "Neurogenesis", "Glial cell",
    "Prefrontal cortex", "Amygdala", "Hippocampus",
    "Cerebellum", "Brainstem", "Spinal cord",
    "Peripheral nervous system", "Autonomic nervous system",
    "Neurological disorder", "Epilepsy", "Multiple sclerosis",
    "Attention deficit hyperactivity disorder", "Dyslexia",
    "Mirror neuron", "Reward system (psychology)",
    # ── Ecology & Evolution ──────────────────────────────────────────────────
    "Ecosystem", "Biome", "Invasive species", "Conservation biology",
    "Population ecology", "Community ecology", "Predation",
    "Competition (biology)", "Coevolution", "Convergent evolution",
    "Adaptive radiation", "Mass extinction", "Cambrian explosion",
    "Dinosaur", "Human evolution", "Homo sapiens", "Primate",
    "Animal locomotion", "Animal flight", "Pollination",
    "Seed dispersal", "Decomposer", "Nitrogen fixation",
    "Trophic level", "Keystone species", "Apex predator",
    "Mutualism (biology)", "Mycorrhiza", "Lichens",
    # ── Technology & Engineering ─────────────────────────────────────────────
    "Artificial intelligence", "Machine learning", "Neural network",
    "Deep learning", "Computer vision", "Natural language processing",
    "Robotics", "Internet", "World Wide Web", "Integrated circuit",
    "Microprocessor", "Computer data storage", "Nanotechnology",
    "3D printing", "Electric vehicle", "Autonomous vehicle",
    "Spacecraft propulsion", "Nuclear reactor", "Fiber optics",
    "Global Positioning System", "Radar", "Sonar", "Telescope",
    "Electron microscope", "CERN", "Large Hadron Collider",
    "Internet of things", "Blockchain", "Augmented reality",
    "Virtual reality", "Quantum cryptography", "Biotechnology",
    "Synthetic biology", "Biomaterial", "Drone (unmanned aircraft)",
]


# ── Helpers ────────────────────────────────────────────────────────────────────
def fetch_article(topic: str) -> Document | None:
    """Fetch a Wikipedia article and return as a LangChain Document."""
    def _make_doc(page) -> Document:
        return Document(
            page_content=page.content,
            metadata={"title": page.title, "url": page.url, "source": "wikipedia"},
        )
    # Try exact title first (no auto-suggest to avoid misfires like Evolution→Revolution)
    try:
        return _make_doc(wikipedia.page(topic, auto_suggest=False))
    except wikipedia.DisambiguationError as e:
        # Pick the option that best matches the topic name
        best = next((o for o in e.options if topic.lower() in o.lower()), e.options[0])
        try:
            return _make_doc(wikipedia.page(best, auto_suggest=False))
        except Exception:
            return None
    except wikipedia.PageError:
        # Fall back to search and take the top result
        try:
            results = wikipedia.search(topic, results=3)
            for r in results:
                try:
                    return _make_doc(wikipedia.page(r, auto_suggest=False))
                except Exception:
                    continue
        except Exception:
            pass
        return None
    except Exception:
        return None


def get_embeddings(embed_model: str) -> HuggingFaceEmbeddings:
    """Return a HuggingFace embeddings object (downloads model on first use)."""
    return HuggingFaceEmbeddings(
        model_name=embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def ingest(topics: list[str], embed_model: str, persist_dir: str) -> None:
    """Fetch Wikipedia articles, split into chunks, and store in ChromaDB."""
    wikipedia.set_lang("en")

    # ── Fetch articles ──────────────────────────────────────────────────────────
    documents: list[Document] = []
    print(f"\nFetching {len(topics)} Wikipedia article(s)...\n")
    for topic in topics:
        print(f"  {topic:<40}", end="", flush=True)
        doc = fetch_article(topic)
        if doc:
            documents.append(doc)
            print(f"✓  ({len(doc.page_content):>9,} chars)  →  {doc.metadata['title']}")
        else:
            print("✗  (skipped — not found or ambiguous)")

    if not documents:
        print("\nNo articles were fetched. Exiting.")
        sys.exit(1)

    # ── Split into chunks ───────────────────────────────────────────────────────
    print(f"\nSplitting {len(documents)} article(s) into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks):,} chunks.")

    # ── Embed and store ─────────────────────────────────────────────────────────
    print(f"\nLoading embedding model '{embed_model}' from HuggingFace...")
    print("(Model downloads automatically on first run, then cached locally)\n")
    embeddings = get_embeddings(embed_model)

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print("Adding to existing vector store...")
        vs = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
        vs.add_documents(chunks)
    else:
        print("Creating new vector store...")
        Chroma.from_documents(
            documents=chunks, embedding=embeddings, persist_directory=persist_dir
        )

    print(f"\n✅  Done!  {len(chunks):,} chunks stored in '{persist_dir}'")
    print("Start the chatbot:  streamlit run app.py\n")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest Wikipedia science articles into ChromaDB"
    )
    parser.add_argument(
        "--topics",
        nargs="*",
        help="Topics to ingest (uses all 500 default science topics if omitted)",
    )
    parser.add_argument(
        "--embed",
        default=DEFAULT_EMBED_MODEL,
        dest="embed_model",
        help=f"HuggingFace embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--dir",
        default=PERSIST_DIR,
        help=f"Directory to persist the vector store (default: {PERSIST_DIR})",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete existing DB and re-ingest from scratch",
    )
    args = parser.parse_args()

    if args.fresh and os.path.exists(args.dir):
        import shutil
        shutil.rmtree(args.dir)
        print(f"🗑  Deleted existing DB at '{args.dir}'")

    print(f"Topics to ingest: {len(args.topics or DEFAULT_TOPICS)}")
    ingest(
        topics=args.topics or DEFAULT_TOPICS,
        embed_model=args.embed_model,
        persist_dir=args.dir,
    )
