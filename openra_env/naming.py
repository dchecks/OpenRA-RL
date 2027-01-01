from openra_env.game_data import RA_BUILDINGS, RA_UNITS

FAKES = {
    "facf": "fact", "fpwr": "powr", "fapw": "apwr", "tenf": "tent", "weaf": "weap", "domf": "dome",
    "fixf": "fix", "atef": "atek", "pdof": "pdox", "mslf": "mslo", "syrf": "syrd", "spef": "spen",
}
VARIANTS = {"brik": "Concrete Wall", "sbag": "Sandbag Wall", "fenc": "Wire Fence", "afld.ukraine": "Ukrainian Airfield", "spy.england": "English Spy"}
NAMES = {code: stats["name"] for code, stats in {**RA_UNITS, **RA_BUILDINGS}.items()}
NAMES.update({fake: f"Fake {NAMES[real]}" for fake, real in FAKES.items()})
NAMES.update(VARIANTS)


def describe(code: str) -> str:
    return f"{NAMES[code]} ({code})" if code in NAMES else code
