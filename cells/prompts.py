from column.prompts import load_prompt


def cell_classifier_prompt(directory=None) -> str:
    return load_prompt("cell_classifier.md", directory)
