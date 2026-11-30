from column.prompts import load_prompt


def hld_prompt(directory=None) -> str:
    return load_prompt("hld.md", directory)
