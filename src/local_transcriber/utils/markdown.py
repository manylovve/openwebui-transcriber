import html


def render_plain(text):
    text = html.escape(" ".join(text.split()), quote=False)
    for character in "\\`*_[]!|":
        text = text.replace(character, "\\" + character)
    return text
