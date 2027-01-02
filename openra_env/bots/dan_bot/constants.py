from enum import StrEnum


class Building(StrEnum):
    CONSTRUCTION_YARD = "fact"
    POWER_PLANT = "powr"
    ADVANCED_POWER_PLANT = "apwr"
    ORE_REFINERY = "proc"
    ORE_SILO = "silo"
    WAR_FACTORY = "weap"
    RADAR_DOME = "dome"
    SERVICE_DEPOT = "fix"

    ALLIED_BARRACKS = "tent"
    ALLIED_TECH_CENTER = "atek"
    HELIPAD = "hpad"
    NAVAL_YARD = "syrd"

    SOVIET_BARRACKS = "barr"
    SOVIET_TECH_CENTER = "stek"
    AIRFIELD = "afld"
    SUB_PEN = "spen"
    KENNEL = "kenn"

    PILLBOX = "pbox"
    CAMO_PILLBOX = "hbox"
    TURRET = "gun"
    AA_GUN = "agun"
    GAP_GENERATOR = "gap"
    CHRONOSPHERE = "pdox"

    FLAME_TOWER = "ftur"
    TESLA_COIL = "tsla"
    SAM_SITE = "sam"
    IRON_CURTAIN = "iron"
    MISSILE_SILO = "mslo"

    SANDBAG_WALL = "sbag"
    WIRE_FENCE = "fenc"
    CONCRETE_WALL = "brik"

    FAKE_CONSTRUCTION_YARD = "facf"
    FAKE_POWER_PLANT = "fpwr"
    FAKE_ADVANCED_POWER_PLANT = "fapw"
    FAKE_ALLIED_BARRACKS = "tenf"
    FAKE_WAR_FACTORY = "weaf"
    FAKE_RADAR_DOME = "domf"
    FAKE_SERVICE_DEPOT = "fixf"
    FAKE_ALLIED_TECH_CENTER = "atef"
    FAKE_NAVAL_YARD = "syrf"
    FAKE_SUB_PEN = "spef"
    FAKE_CHRONOSPHERE = "pdof"
    FAKE_MISSILE_SILO = "mslf"
