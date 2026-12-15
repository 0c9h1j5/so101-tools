"""Explicit online setup only."""
from urllib.request import urlopen
from models import DIRECTORY, HASHES, checked, verify


def main():
    DIRECTORY.mkdir(exist_ok=True)
    for name in HASHES:
        path = DIRECTORY / (name + ".task")
        if not path.exists():
            group = name.removesuffix("_lite")
            url = f"https://storage.googleapis.com/mediapipe-models/{group}/{name}/float16/1/{path.name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            verify(name, data)
            with path.open("xb") as out:
                out.write(data)
        print(checked(name), HASHES[name])


if __name__ == "__main__":
    main()
