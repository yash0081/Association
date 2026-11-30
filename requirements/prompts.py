from column.prompts import load_prompt


def ears_writer_prompt(directory=None) -> str:
    return load_prompt("ears_writer.md", directory)


def ears_top_prompt(directory=None) -> str:
    return load_prompt("ears_top.md", directory)
