import re

UNITS = {
    "e1": "Rifle Infantry", "e2": "Grenadier", "e3": "Rocket Soldier", "e4": "Flamethrower", "e6": "Engineer", "e7": "Tanya", "medi": "Medic", "mech": "Mechanic", "spy": "Spy",
    "thf": "Thief", "shok": "Shock Trooper", "dog": "Attack Dog", "1tnk": "Light Tank", "2tnk": "Medium Tank", "3tnk": "Heavy Tank", "4tnk": "Mammoth Tank", "v2rl": "V2 Rocket Launcher",
    "jeep": "Ranger", "apc": "APC", "arty": "Artillery", "harv": "Ore Truck", "mcv": "MCV", "ftrk": "Flak Truck", "mnly": "Minelayer", "ttnk": "Tesla Tank", "ctnk": "Chrono Tank",
    "stnk": "Phase Transport", "qtnk": "MAD Tank", "dtrk": "Demolition Truck", "mgg": "Mobile Gap Generator", "mrj": "Mobile Radar Jammer", "truk": "Supply Truck", "heli": "Longbow",
    "hind": "Hind", "mh60": "Black Hawk", "tran": "Chinook", "yak": "Yak", "mig": "MiG", "ss": "Submarine", "dd": "Destroyer", "ca": "Cruiser", "pt": "Gunboat", "lst": "Transport",
    "msub": "Missile Submarine",
}
BUILDINGS = {
    "fact": "Construction Yard", "powr": "Power Plant", "apwr": "Advanced Power Plant", "barr": "Soviet Barracks", "tent": "Allied Barracks", "proc": "Ore Refinery", "weap": "War Factory",
    "dome": "Radar Dome", "fix": "Service Depot", "atek": "Allied Tech Center", "stek": "Soviet Tech Center", "hpad": "Helipad", "afld": "Airfield", "spen": "Sub Pen", "syrd": "Naval Yard",
    "silo": "Ore Silo", "kenn": "Kennel", "pbox": "Pillbox", "hbox": "Camo Pillbox", "gun": "Turret", "ftur": "Flame Tower", "tsla": "Tesla Coil", "agun": "AA Gun", "sam": "SAM Site",
    "gap": "Gap Generator", "iron": "Iron Curtain", "pdox": "Chronosphere", "mslo": "Missile Silo",
}
FAKES = {
    "facf": "fact", "fpwr": "powr", "fapw": "apwr", "tenf": "tent", "weaf": "weap", "domf": "dome",
    "fixf": "fix", "atef": "atek", "pdof": "pdox", "mslf": "mslo", "syrf": "syrd", "spef": "spen",
}
VARIANTS = {"brik": "Concrete Wall", "sbag": "Sandbag Wall", "fenc": "Wire Fence", "afld.ukraine": "Ukrainian Airfield", "spy.england": "English Spy"}
NAMES = {**UNITS, **BUILDINGS}
NAMES.update({fake: f"Fake {NAMES[real]}" for fake, real in FAKES.items()})
NAMES.update(VARIANTS)
CODES_BY_NAME = {name.lower(): code for code, name in NAMES.items()}
PRODUCTION_ITEM = re.compile(r"^(?P<code>[a-z0-9.]+)(?P<rest>@.*)$")
BRACKETED_CODE = re.compile(r"\((?P<code>[a-z0-9.]+)\)\s*$")


def describe(code: str) -> str:
    return f"{NAMES[code]} ({code})" if code in NAMES else code


def for_llm(value: object) -> object:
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
