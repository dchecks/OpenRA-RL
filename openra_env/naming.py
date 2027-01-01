import re

from openra_env.game_data import RA_BUILDINGS, RA_UNITS

FAKES = {
    "facf": "fact", "fpwr": "powr", "fapw": "apwr", "tenf": "tent", "weaf": "weap", "domf": "dome",
    "fixf": "fix", "atef": "atek", "pdof": "pdox", "mslf": "mslo", "syrf": "syrd", "spef": "spen",
}
VARIANTS = {"brik": "Concrete Wall", "sbag": "Sandbag Wall", "fenc": "Wire Fence", "afld.ukraine": "Ukrainian Airfield", "spy.england": "English Spy"}
NAMES = {code: stats["name"] for code, stats in {**RA_UNITS, **RA_BUILDINGS}.items()}
NAMES.update({fake: f"Fake {NAMES[real]}" for fake, real in FAKES.items()})
NAMES.update(VARIANTS)
CODES_BY_NAME = {name.lower(): code for code, name in NAMES.items()}
PRODUCTION_ITEM = re.compile(r"^(?P<code>[a-z0-9.]+)(?P<rest>@.*)$")
BRACKETED_CODE = re.compile(r"\((?P<code>[a-z0-9.]+)\)\s*$")


def describe(code: str) -> str:
    return f"{NAMES[code]} ({code})" if code in NAMES else code


def for_llm(value):
    if isinstance(value, dict):
        return {describe(key) if isinstance(key, str) else key: for_llm(item) for key, item in value.items()}
    if isinstance(value, list):
        return [for_llm(item) for item in value]
    if isinstance(value, str):
        if value in NAMES:
            return describe(value)
        production = PRODUCTION_ITEM.match(value)
        if production and production.group("code") in NAMES:
            return describe(production.group("code")) + production.group("rest")
    return value


def code_from_llm(value: str) -> str:
    bracketed = BRACKETED_CODE.search(value)
    if bracketed and bracketed.group("code") in NAMES:
        return bracketed.group("code")
    return CODES_BY_NAME.get(value.strip().lower(), value)


def args_from_llm(args: dict) -> dict:
    return {key: code_from_llm(item) if isinstance(item, str) else item for key, item in args.items()}
