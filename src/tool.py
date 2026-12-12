import json


class Tools:
    @staticmethod
    def _load_index(path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
