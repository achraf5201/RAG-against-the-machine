import json


class Tools:
    @staticmethod
    def _load_metadata(path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
