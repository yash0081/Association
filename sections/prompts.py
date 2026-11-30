from column.prompts import load_prompt


def section_labeler_prompt(directory=None) -> str:
    return load_prompt("section_labeler.md", directory)
