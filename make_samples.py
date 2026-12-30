"""Create the two sample Word documents (invented text for testing)."""
from pathlib import Path

from docx import Document

OUT = Path(__file__).parent / "sample_documents"

ORIGINAL = [
    "Rainwater harvesting collects runoff from rooftops and stores it for later use.",
    "A well-designed system can reduce a household's dependence on municipal water supply.",
    "The first flush of rain should be diverted because it carries dust and bird droppings.",
    "Storage tanks must be covered to prevent mosquitoes from breeding.",
    "Regular maintenance of gutters and filters keeps the collected water clean.",
    "Many cities now require new buildings to include a harvesting structure.",
]

# (intended relationship, text). The labels describe how each line was written;
# they are NOT model output.
SUSPECT = [
    ("copied", ORIGINAL[0]),
    ("light edit", "A well-designed system can lower a household's dependence on the municipal water supply."),
    ("paraphrase", "Because the earliest rainfall washes off dirt and bird waste, it ought to be channelled away from the tank."),
    ("paraphrase", "To stop mosquitoes laying eggs, keep a lid on the water container."),
    ("same topic", "Farmers in dry regions often build small ponds to hold monsoon water for irrigation."),
    ("unrelated", "The school football team won its final match by two goals on Saturday."),
    ("negated", "Storage tanks must not be covered to prevent mosquitoes from breeding."),
]


def write(name, title, sentences):
    document = Document()
    document.add_heading(title, level=1)
    for text in sentences:
        document.add_paragraph(text)
    document.save(OUT / name)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write("original.docx", "Rainwater Harvesting", ORIGINAL)
    write("suspect.docx", "Saving Water", [text for _, text in SUSPECT])
    print(f"Sample documents written to {OUT}")
