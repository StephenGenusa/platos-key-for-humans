"""Zero-dependency Aho-Corasick entity matcher for automatic SubjectDeltaBank serving.

Scans arbitrary prompts in O(len(prompt)) time to locate banked subjects (and
optional aliases) with word-boundary checks, longest-match-first overlap
resolution, and a conservative common-word denylist to prevent false triggers
on general prose.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

MentionPolicy = Literal["last", "first", "longest"]
ContextGateMode = Literal["domain", "entity", "hybrid"]

DEFAULT_COMMON_STOPWORDS: frozenset[str] = frozenset(
    {
        # Function words, pronouns, auxiliaries, numbers, common nouns/months
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "day", "get", "has", "him", "his",
        "how", "man", "new", "now", "old", "see", "two", "way", "who", "may",
        "its", "she", "use", "what", "when", "where", "which", "that", "this",
        "with", "from", "they", "have", "been", "more", "will", "about", "into",
        "over", "after", "most", "also", "made", "many", "time", "first", "year",
        "years", "other", "some", "such", "than", "then", "them", "these", "those",
        "only", "very", "just", "well", "back", "even", "good", "high", "long",
        "much", "same", "take", "part", "work", "life", "world", "people", "state",
        "city", "country", "name", "place", "house", "school", "home", "water",
        "light", "power", "order", "point", "group", "family", "music", "film",
        "book", "game", "song", "album", "band", "team", "river", "island", "king",
        "queen", "war", "peace", "love", "time", "gold", "red", "blue", "green",
        "black", "white", "north", "south", "east", "west", "spring", "summer",
        "winter", "fall", "march", "april", "june", "july", "august", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "air", "art", "age", "act", "bar", "bay", "box", "car", "cat", "dog",
        "end", "eye", "far", "few", "fun", "god", "hat", "ice", "job", "key",
        "law", "let", "lot", "low", "map", "men", "net", "oil", "own", "pay",
        "per", "pop", "pro", "put", "run", "say", "sea", "set", "sir", "son",
        "sun", "tax", "top", "try", "van", "win", "yes", "yet", "zero",
        "answer", "question", "sentence", "language", "capital", "company",
        "university", "national", "international", "american", "english",
        "french", "german", "spanish", "russian", "chinese", "japanese",
        "general", "major", "public", "social", "system", "model", "human",
        "animal", "plant", "earth", "space", "science", "history", "nature",
        "energy", "force", "sound", "heat", "mass", "cell", "blood", "body",
        "food", "hand", "head", "heart", "mind", "word", "line", "side",
        "area", "form", "case", "fact", "idea", "kind", "list", "plan",
        "role", "rule", "sign", "site", "size", "step", "term", "test",
        "type", "unit", "view", "week", "month", "story", "paper", "money",
        "price", "value", "level", "rate", "data", "code", "file", "text",
        "true", "false", "none", "null", "unknown", "other", "another",
    }
)

# High-frequency English words used by tiered_case=True to decide when a multi-word
# cased title (e.g. "New World", "The Office", "Common Law") must keep exact case matching.
TIERED_COMMON_WORDS: frozenset[str] = DEFAULT_COMMON_STOPWORDS | frozenset(
    {
        "a", "an", "as", "at", "be", "by", "do", "go", "he", "i", "if", "in", "is", "it",
        "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
        "about", "above", "across", "action", "after", "again", "against", "ahead", "almost",
        "alone", "along", "already", "always", "among", "amount", "ancient", "angel",
        "angry", "apple", "around", "audience", "author", "away", "baby", "bad", "ball", "bank", "base",
        "bat", "battle", "beach", "bear", "beat", "beauty", "become", "bed", "before", "begin",
        "beginning", "behind", "being", "below", "best", "better", "between", "beyond", "big", "bill",
        "bird", "birth", "bit", "blade", "blind", "block", "board", "boat", "born", "both", "bottle", "bottom",
        "bow", "boy", "brain", "branch", "bread", "break", "breast", "bridge", "bright", "bring", "brother",
        "brown", "build", "burn", "business", "cage", "call", "camp", "card", "care", "carry",
        "catch", "cause", "center", "centre", "century", "certain", "chain", "chair",
        "chance", "change", "channel", "chapter", "character", "charge", "check", "chicken", "chief",
        "child", "children", "choice", "christmas", "church", "circle", "class", "clean", "clear",
        "clock", "close", "cloud", "club", "coast", "cold", "color", "colour", "come",
        "common", "complete", "computer", "control", "conversation", "cool", "copy", "corner", "cost", "could", "count",
        "county", "couple", "course", "court", "cover", "cream", "create", "crime", "cross", "crowd",
        "crown", "cry", "cube", "culture", "cup", "current", "cut", "dance", "danger", "dark",
        "daughter", "dead", "deal", "dear", "death", "deep", "defense", "degree", "design",
        "desire", "detail", "devil", "die", "different", "direct", "director", "dirt", "dirty",
        "disease", "distance", "district", "doctor", "door", "double", "down", "dragon",
        "drama", "draw", "dream", "dress", "drink", "drive", "drop", "drug", "dry", "duck", "dust",
        "duty", "each", "ear", "early", "easy", "eat", "edge", "edition", "education",
        "effect", "effort", "egg", "eight", "either", "election", "electric", "element",
        "eleven", "else", "empire", "empty", "enemy", "engine", "enough", "enter", "equal",
        "escape", "evening", "event", "ever", "every", "evil", "exact", "example", "exchange",
        "exist", "experience", "extra", "face", "factor", "fail", "fair", "faith", "falling",
        "false", "fame", "famous", "farm", "fast", "fat", "father", "fault", "fear", "feature",
        "federal", "feed", "feel", "feeling", "female", "field", "fifteen", "fifth", "fifty",
        "fight", "figure", "fill", "final", "find", "fine", "finger", "finish", "fire", "firm",
        "fish", "five", "fix", "flag", "flat", "flight", "floor", "flow", "flower", "fly",
        "focus", "follow", "foot", "football", "foreign", "forest", "forever", "forget",
        "former", "fort", "fortune", "forty", "forward", "fossil", "found", "foundation", "four", "frame", "free",
        "freedom", "fresh", "friend", "front", "fruit", "full", "function", "fund", "funny",
        "future", "gain", "garden", "gas", "gate", "gather", "generation", "gentle", "ghost",
        "giant", "gift", "girl", "give", "glass", "global", "glory", "goal", "golden", "gone",
        "government", "grace", "grade", "grand", "grant", "grass", "grave", "gray", "great",
        "grey", "ground", "grow", "growth", "guard", "guess", "guest", "guide", "gun", "guy",
        "hair", "half", "hall", "hang", "happen", "happy", "harbor", "hard", "harm", "hate",
        "head", "health", "hear", "heaven", "heavy", "height", "hell", "hello", "help", "here",
        "hero", "hide", "hill", "hit", "hold", "hole", "holiday", "holy", "honest", "honey",
        "honor", "honour", "hope", "horse", "hospital", "host", "hot", "hotel", "hour", "huge",
        "hundred", "hunt", "hunter", "hurry", "hurt", "husband", "ideal", "image", "imagine",
        "impact", "important", "include", "income", "increase", "independent", "index",
        "industry", "info", "information", "inside", "instead", "interest", "iron", "issue",
        "item", "jacket", "jail", "jam", "jazz", "join", "joint", "joke", "journal", "journey",
        "joy", "judge", "jump", "jungle", "junior", "justice", "keep", "kick", "kid", "kill",
        "killer", "kingdom", "kiss", "kitchen", "knee", "knife", "knight", "knock", "know",
        "knowledge", "label", "labor", "labour", "lack", "lady", "lake", "lamp", "land",
        "lane", "large", "last", "late", "later", "laugh", "launch", "layer", "lead", "leader",
        "league", "learn", "least", "leather", "leave", "left", "leg", "legal", "legend",
        "length", "less", "lesson", "letter", "liberty", "library", "license", "lie", "lift",
        "limit", "link", "lion", "lip", "liquid", "listen", "little", "live", "living", "load",
        "loan", "local", "lock", "logic", "lonely", "look", "loop", "lord", "lose", "loss",
        "lost", "loud", "lover", "lower", "loyal", "luck", "lucky", "lunch", "machine", "mad",
        "magic", "mail", "main", "make", "male", "mall", "manage", "manager", "manner",
        "march", "mark", "market", "marriage", "marry", "mask", "master", "match", "material",
        "matter", "maximum", "meal", "mean", "meaning", "measure", "meat", "media", "medical",
        "medicine", "medium", "meet", "meeting", "member", "memory", "mental", "mention",
        "menu", "mercy", "metal", "meter", "method", "mice", "middle", "midnight", "might", "mile",
        "military", "milk", "million", "mine", "mineral", "minimum", "minister", "minor",
        "minute", "miracle", "mirror", "miss", "mission", "mistake", "mix", "mobile", "mode",
        "modern", "moment", "money", "monkey", "monster", "moon", "moral", "morning", "mother",
        "motion", "motor", "mount", "mountain", "mouse", "mouth", "move", "movement", "movie",
        "murder", "muscle", "museum", "mutual", "mystery", "myth", "naked", "narrow", "nation",
        "native", "natural", "near", "nearly", "necessary", "neck", "need", "negative",
        "neighbor", "neither", "nerve", "nest", "network", "neutral", "never", "news", "next",
        "nice", "night", "nine", "noble", "noise", "none", "normal", "nose", "note", "nothing",
        "notice", "novel", "nuclear", "number", "nurse", "object", "observe", "obtain",
        "obvious", "occasion", "occupation", "ocean", "odd", "offer", "office", "officer",
        "official", "often", "okay", "once", "onto", "open", "opening", "opera", "operate",
        "operation", "opinion", "opposite", "option", "orange", "orbit", "ordinary", "organ",
        "organic", "origin", "original", "ought", "outside", "oven", "overall", "owner",
        "pace", "pack", "package", "page", "pain", "paint", "painter", "painting", "pair",
        "palace", "pale", "palm", "panel", "panic", "parade", "paradise", "parent", "park",
        "parliament", "partner", "party", "pass", "passage", "passenger", "passion", "past",
        "patch", "path", "patient", "pattern", "pause", "payment", "peak", "pearl", "pen",
        "penalty", "pencil", "penny", "percent", "perfect", "perform", "performance", "perhaps",
        "period", "permanent", "permit", "person", "personal", "phase", "phone", "photo",
        "phrase", "physical", "piano", "pick", "picture", "piece", "pig", "pile", "pilot",
        "pin", "pine", "pink", "pipe", "pirate", "pit", "pitch", "pizza", "plain", "plane",
        "planet", "plastic", "plate", "platform", "play", "player", "pleasant", "please",
        "pleasure", "plenty", "plot", "plug", "plus", "pocket", "poem", "poet", "poetry",
        "poison", "pole", "police", "policy", "polish", "polite", "political", "politics",
        "poll", "pollution", "pond", "pool", "poor", "popular", "population", "porch", "port",
        "portion", "portrait", "pose", "position", "positive", "possess", "possible", "post",
        "pot", "potato", "potential", "pound", "pour", "poverty", "powder", "practice",
        "praise", "pray", "prayer", "predict", "prefer", "pregnant", "premier", "prepare",
        "presence", "present", "preserve", "president", "press", "pressure", "pretty",
        "prevent", "previous", "pride", "priest", "primary", "prime", "prince", "princess",
        "principal", "principle", "print", "prior", "prison", "prisoner", "privacy", "private",
        "prize", "probably", "problem", "procedure", "proceed", "process", "produce", "producer",
        "product", "production", "profession", "professor", "profile", "profit", "program",
        "progress", "project", "promise", "promote", "proof", "proper", "property", "proposal",
        "propose", "prospect", "protect", "protection", "protein", "protest", "proud", "prove",
        "provide", "province", "provision", "psych", "pub", "publish", "pull", "pump", "punch",
        "punish", "pupil", "purchase", "pure", "purple", "purpose", "pursue", "push", "puzzle",
        "quality", "quantity", "quarter", "quest", "quick", "quiet", "quit", "quite", "quote",
        "rabbit", "race", "racial", "rack", "radar", "radio", "rage", "raid", "rail", "railway",
        "rain", "rainbow", "raise", "rally", "ranch", "random", "range", "rank", "rapid", "rare",
        "rat", "rather", "ratio", "raw", "ray", "razor", "reach", "react", "reaction", "read", "reader",
        "reading", "ready", "real", "reality", "realize", "really", "realm", "rear", "reason",
        "rebel", "recall", "receive", "recent", "recipe", "recognize", "recommend", "record",
        "recover", "recovery", "recruit", "reduce", "refer", "reference", "reflect", "reform",
        "refuge", "refuse", "regard", "regime", "region", "regional", "register", "regret",
        "regular", "reject", "relate", "relation", "relative", "relax", "release", "relevant",
        "relief", "religion", "religious", "rely", "remain", "remark", "remedy", "remember",
        "remind", "remote", "remove", "rent", "repair", "repeat", "replace", "reply", "report",
        "reporter", "represent", "republic", "request", "require", "rescue", "research",
        "reserve", "resident", "resist", "resolve", "resort", "resource", "respect", "respond",
        "response", "rest", "restaurant", "restore", "restrict", "result", "resume", "retail",
        "retain", "retire", "retreat", "return", "reveal", "revenge", "revenue", "reverse",
        "review", "revolution", "reward", "rhythm", "rice", "rich", "rid", "ride", "rider",
        "ridge", "rifle", "right", "ring", "riot", "rise", "risk", "ritual", "rival", "road",
        "roar", "rob", "robe", "robot", "rock", "rocket", "rod", "roll", "romance", "romantic",
        "roof", "room", "root", "rope", "rose", "rough", "round", "route", "routine", "row",
        "royal", "rub", "rubber", "rude", "rug", "ruin", "ruler", "rumor", "runner", "running",
        "rural", "rush", "rust", "sacred", "sacrifice", "sad", "saddle", "safe", "safety",
        "sage", "sail", "sailor", "saint", "sake", "salad", "salary", "sale", "salmon", "salon",
        "salt", "salute", "sample", "sand", "sandwich", "satellite", "satisfy", "sauce", "save",
        "saving", "scale", "scan", "scandal", "scare", "scarf", "scatter", "scene", "schedule",
        "scheme", "scholar", "score", "scout", "scrap", "scratch", "scream", "screen", "screw",
        "script", "sculpture", "seal", "search", "season", "seat", "second", "secret",
        "secretary", "section", "sector", "secure", "security", "seed", "seek", "seem", "seize",
        "select", "selection", "self", "sell", "senate", "senator", "send", "senior", "sense",
        "sensitive", "separate", "sequence", "series", "serious", "servant", "serve", "server",
        "service", "session", "setting", "settle", "seven", "several", "severe", "sex",
        "shade", "shadow", "shaft", "shake", "shall", "shallow", "shame", "shape", "share",
        "shark", "sharp", "shatter", "shave", "sheep", "sheer", "sheet", "shelf", "shell",
        "shelter", "shepherd", "sheriff", "shield", "shift", "shine", "ship", "shirt", "shock",
        "shoe", "shoot", "shop", "shore", "short", "shot", "should", "shoulder", "shout",
        "show", "shower", "shrink", "shut", "shuttle", "shy", "sick", "siege", "sigh", "sight",
        "signal", "signature", "silence", "silent", "silk", "silly", "silver", "similar",
        "simple", "simply", "sin", "since", "sing", "singer", "single", "sink", "sister", "sit",
        "situation", "six", "sixteen", "sixth", "sixty", "skeleton", "sketch", "ski", "skill",
        "skin", "skip", "skirt", "skull", "sky", "slab", "slam", "slap", "slave", "slavery",
        "sleep", "sleeve", "slice", "slide", "slight", "slim", "slip", "slope", "slot", "slow",
        "small", "smart", "smash", "smell", "smile", "smoke", "smooth", "snake", "snap",
        "snatch", "sneak", "snow", "soak", "soap", "soar", "soccer", "society", "sock",
        "socket", "soda", "sofa", "soft", "software", "soil", "solar", "soldier", "sole",
        "solid", "solo", "solution", "solve", "somebody", "someday", "somehow", "someone",
        "something", "sometimes", "somewhat", "somewhere", "soon", "sore", "sorrow", "sorry",
        "sort", "soul", "soup", "sour", "source", "southern", "sovereign", "soviet", "sow",
        "span", "spare", "spark", "speak", "speaker", "spear", "special", "species", "specific",
        "specimen", "spectacle", "spectrum", "speech", "speed", "spell", "spend", "sphere",
        "spice", "spider", "spike", "spill", "spin", "spine", "spiral", "spirit", "spiritual",
        "spit", "spite", "splash", "split", "spoil", "sponsor", "spoon", "sport", "spot",
        "spouse", "spray", "spread", "sprint", "spy", "squad", "square", "squeeze", "stab",
        "stable", "stack", "stadium", "staff", "stage", "stain", "stair", "stake", "stale",
        "stalk", "stall", "stamp", "stand", "standard", "standing", "star", "stare", "stark",
        "start", "starve", "statement", "station", "statue", "status", "stay", "steady",
        "steak", "steal", "steam", "steel", "steep", "steer", "stem", "stereo", "stern", "stew",
        "stick", "sticky", "stiff", "still", "sting", "stir", "stitch", "stock", "stomach",
        "stone", "stool", "stop", "storage", "store", "storm", "stout", "stove", "straight",
        "strain", "strand", "strange", "stranger", "strap", "strategy", "straw", "stray",
        "streak", "stream", "street", "strength", "stress", "stretch", "strict", "stride",
        "strike", "string", "strip", "stripe", "strive", "stroke", "stroll", "strong",
        "structure", "struggle", "stubborn", "stuck", "student", "studio", "study", "stuff",
        "stumble", "stump", "stun", "stupid", "sturdy", "style", "subject", "submit",
        "subscribe", "substance", "subtle", "suburb", "succeed", "success", "suck", "sudden",
        "sue", "suffer", "sugar", "suggest", "suit", "suitable", "suite", "sum", "summary",
        "summit", "summon", "super", "superior", "supervise", "supper", "supply", "support",
        "suppose", "supreme", "sure", "surf", "surface", "surge", "surgeon", "surgery",
        "surplus", "surprise", "surrender", "surround", "survey", "survive", "suspect",
        "suspend", "sustain", "swallow", "swamp", "swan", "swap", "swarm", "sway", "swear",
        "sweat", "sweater", "sweep", "sweet", "swell", "swift", "swim", "swing", "switch",
        "sword", "symbol", "sympathy", "symptom", "syndrome", "table", "tablet", "tackle",
        "tactic", "tag", "tail", "tailor", "talent", "talk", "tall", "tame", "tank", "tap",
        "tape", "target", "tariff", "task", "taste", "tattoo", "tavern", "taxi", "tea",
        "teach", "teacher", "teaching", "tear", "tease", "technical", "technique", "technology",
        "teen", "teeth", "telephone", "telescope", "television", "tell", "temper", "temple",
        "temporary", "tempt", "tenant", "tend", "tender", "tennis", "tenor", "tense", "tension",
        "tent", "tenth", "terminal", "terrace", "terrain", "terrible", "territory", "terror",
        "testimony", "texture", "thank", "theater", "theatre", "theft", "their", "them",
        "theme", "themselves", "theory", "therapy", "there", "therefore", "thermal", "thesis",
        "thick", "thief", "thigh", "thin", "thing", "think", "thinking", "third", "thirst",
        "thirteen", "thirty", "thorn", "thorough", "though", "thought", "thousand", "thread",
        "threat", "threshold", "thrift", "thrill", "thrive", "throat", "throne", "through",
        "throw", "thrust", "thumb", "thunder", "thus", "ticket", "tide", "tidy", "tie",
        "tiger", "tight", "tile", "till", "tilt", "timber", "timid", "tin", "tiny", "tip",
        "tire", "tired", "tissue", "title", "toast", "tobacco", "today", "toe", "together",
        "toilet", "token", "tolerate", "toll", "tomato", "tomb", "tomorrow", "ton", "tone",
        "tongue", "tonight", "too", "tool", "tooth", "topic", "torch", "tornado", "torpedo",
        "torrent", "tortoise", "torture", "toss", "total", "touch", "tough", "tour", "tourist",
        "tournament", "tow", "toward", "towards", "towel", "tower", "town", "toxic", "toy",
        "trace", "track", "tractor", "trade", "tradition", "traffic", "tragedy", "tragic",
        "trail", "trailer", "train", "trainer", "training", "trait", "traitor", "tram",
        "trample", "trance", "transfer", "transform", "transit", "translate", "transmit",
        "transport", "trap", "trash", "trauma", "travel", "tray", "tread", "treason",
        "treasure", "treasury", "treat", "treaty", "tree", "trek", "tremble", "trench",
        "trend", "trial", "triangle", "tribal", "tribe", "tribute", "trick", "trigger", "trim",
        "trinity", "trio", "trip", "triple", "triumph", "trivial", "troll", "troop", "trophy",
        "tropical", "trot", "trouble", "trough", "trousers", "trout", "truce", "truck",
        "truly", "trumpet", "trunk", "trust", "truth", "tub", "tube", "tuck", "tuft", "tug",
        "tuition", "tulip", "tumble", "tumor", "tuna", "tune", "tunic", "tunnel", "turban",
        "turbine", "turf", "turkey", "turmoil", "turn", "turtle", "tusk", "tutor", "tuxedo",
        "twelve", "twenty", "twice", "twig", "twilight", "twin", "twine", "twinkle", "twirl",
        "twist", "twitch", "tycoon", "tyrant", "ugly", "ultimate", "ultra", "umbrella",
        "umpire", "unable", "unanimous", "uncertain", "uncle", "under", "undergo",
        "underground", "underline", "undermine", "understand", "undertake", "undo", "uneasy",
        "unfair", "unfold", "unhappy", "unicorn", "uniform", "unify", "union", "unique",
        "unite", "united", "unity", "universal", "universe", "unless", "unlike", "unlikely",
        "unload", "unlock", "unlucky", "unpack", "unpleasant", "unreal", "unrest", "unroll",
        "unsafe", "unseen", "unsteady", "untidy", "untie", "until", "untold", "unusual",
        "unveil", "unwanted", "unwell", "unwilling", "unwind", "unwise", "unworthy", "unwrap",
        "upbeat", "update", "upgrade", "upheaval", "uphill", "uphold", "upkeep", "upland",
        "uplift", "upload", "upon", "upper", "upright", "uprising", "uproar", "uproot",
        "upset", "upshot", "upside", "upstairs", "upstart", "upstream", "uptake", "uptown",
        "upturn", "upward", "uranium", "urban", "urchin", "urge", "urgent", "urine", "urn",
        "usage", "useful", "useless", "user", "usher", "usual", "usually", "utensil",
        "utility", "utilize", "utmost", "utopia", "utter", "vacant", "vacation", "vaccine",
        "vacuum", "vague", "vain", "vale", "valet", "valiant", "valid", "valley", "valor",
        "valuable", "valve", "vampire", "vandal", "vane", "vanguard", "vanilla", "vanish",
        "vanity", "vantage", "vapor", "variable", "variant", "variation", "varied", "variety",
        "various", "varnish", "varsity", "vary", "vase", "vast", "vat", "vault", "veal",
        "vector", "veer", "vegan", "vegetable", "vehicle", "veil", "vein", "velvet", "vendor",
        "veneer", "venom", "vent", "venture", "venue", "verb", "verbal", "verdict", "verge",
        "verify", "vermin", "versatile", "verse", "version", "versus", "vertical", "vessel",
        "vest", "vet", "veteran", "veto", "vex", "via", "viable", "vial", "vibe", "vibrant",
        "vibrate", "vicar", "vice", "vicinity", "vicious", "victim", "victor", "victory",
        "video", "vigil", "vigor", "vile", "villa", "village", "villain", "vine", "vinegar",
        "vineyard", "vintage", "viola", "violate", "violence", "violent", "violet", "violin",
        "viper", "viral", "virgin", "virtual", "virtue", "virus", "visa", "viscount", "vise",
        "visible", "vision", "visit", "visitor", "visor", "vista", "visual", "vital", "vitamin",
        "vivid", "vixen", "vocal", "vocation", "vodka", "vogue", "voice", "void", "volatile",
        "volcano", "volley", "volt", "voltage", "volume", "voluntary", "volunteer", "vomit",
        "voodoo", "vortex", "vote", "voter", "vouch", "voucher", "vow", "vowel", "voyage",
        "vulgar", "vulture", "wad", "waddle", "wade", "wafer", "waffle", "waft", "wag", "wage",
        "wager", "wagon", "waif", "wail", "waist", "wait", "waiter", "waitress", "waive",
        "wake", "walk", "walker", "wall", "wallet", "wallop", "wallow", "walnut", "walrus",
        "waltz", "wand", "wander", "wane", "want", "wanton", "ward", "warden", "wardrobe",
        "ware", "warehouse", "warfare", "warm", "warmth", "warn", "warning", "warp", "warrant",
        "warren", "warrior", "wart", "wary", "wash", "washer", "wasp", "waste", "watch",
        "watchdog", "watcher", "watchful", "watchman", "waterfall", "waterfront", "watermark",
        "watermelon", "waterproof", "watershed", "waterway", "watt", "wave", "waver", "wax",
        "wayfarer", "waylay", "wayside", "wayward", "weak", "weaken", "weakling", "weakness",
        "wealth", "wealthy", "wean", "weapon", "wear", "weary", "weasel", "weather", "weave",
        "weaver", "web", "webcam", "weblog", "website", "wed", "wedding", "wedge", "weed",
        "weekday", "weekend", "weekly", "weep", "weigh", "weight", "weird", "welcome", "weld",
        "welder", "welfare", "wellbeing", "wellness", "welt", "wench", "western", "wet",
        "wetland", "whack", "whale", "wharf", "what", "whatever", "wheat", "wheedle", "wheel",
        "wheelbarrow", "wheelchair", "wheeze", "whelp", "when", "whence", "whenever", "where",
        "whereas", "whereby", "wherein", "whereof", "wherever", "whet", "whether", "whey",
        "which", "whichever", "whiff", "while", "whim", "whimper", "whimsical", "whine",
        "whinny", "whip", "whiplash", "whir", "whirl", "whirlpool", "whirlwind", "whisk",
        "whisker", "whiskey", "whisky", "whisper", "whistle", "whit", "whiten", "whitewash",
        "whither", "whittle", "whiz", "who", "whoever", "whole", "wholesale", "wholesome",
        "wholly", "whom", "whoop", "whopper", "whore", "whorl", "whose", "why", "wick",
        "wicked", "wicker", "wicket", "wide", "widen", "widespread", "widow", "widower",
        "width", "wield", "wife", "wig", "wiggle", "wild", "wildcat", "wilderness", "wildfire",
        "wildlife", "wile", "will", "willful", "willing", "willow", "wilt", "wily", "wimp",
        "wince", "winch", "wind", "windfall", "windmill", "window", "windpipe", "windshield",
        "windy", "wine", "winery", "wing", "wingspan", "wink", "winner", "winning", "winnow",
        "winsome", "wintry", "wipe", "wiper", "wire", "wireless", "wiretap", "wiring", "wiry",
        "wisdom", "wise", "wisecrack", "wish", "wishful", "wisp", "wispy", "wistful", "wit",
        "witch", "witchcraft", "with", "withdraw", "withdrawal", "wither", "withhold",
        "within", "without", "withstand", "witness", "witticism", "witty", "wizard", "wizardry",
        "wobble", "woe", "woeful", "wok", "wolf", "woman", "womanhood", "womb", "women",
        "wonder", "wonderful", "wonderland", "wondrous", "wonky", "wont", "woo", "wood",
        "woodchuck", "woodcutter", "wooded", "wooden", "woodland", "woodpecker", "woodshed",
        "woodwork", "woody", "woof", "wool", "woolen", "woolly", "woozy", "wording", "wordplay",
        "wordy", "workable", "workaholic", "workbench", "workbook", "workday", "worker",
        "workforce", "workhouse", "working", "workload", "workman", "workout", "workplace",
        "workshop", "workspace", "workstation", "worldwide", "worm", "worn", "worry", "worse",
        "worsen", "worship", "worst", "worth", "worthless", "worthwhile", "worthy", "would",
        "wound", "wraith", "wrangle", "wrap", "wrapper", "wrapping", "wrath", "wreak",
        "wreath", "wreathe", "wreck", "wreckage", "wrecker", "wren", "wrench", "wrest",
        "wrestle", "wrestler", "wretch", "wretched", "wriggle", "wring", "wringer", "wrinkle",
        "wrist", "wristband", "wristwatch", "writ", "write", "writer", "writhe", "writing",
        "written", "wrong", "wrongdoer", "wrongdoing", "wrongful", "wrought", "wry",
        "yacht", "yak", "yam", "yank", "yap", "yard", "yardstick", "yarn", "yawn", "yearbook",
        "yearly", "yearn", "yearning", "yeast", "yell", "yellow", "yelp", "yen", "yeoman",
        "yesterday", "yew", "yield", "yodel", "yoga", "yogi", "yogurt", "yoke", "yokel",
        "yolk", "yonder", "yore", "young", "youngster", "your", "yours", "yourself", "youth",
        "youthful", "yowl", "yucca", "yule", "yummy", "zap", "zeal", "zealot", "zealous",
        "zebra", "zenith", "zephyr", "zeppelin", "zest", "zigzag", "zilch", "zinc", "zing",
        "zip", "zipper", "zircon", "zither", "zodiac", "zombie", "zone", "zoo", "zoology",
        "zoom", "zucchini",
    }
)


_TIERED_DETERMINERS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "my", "your", "our", "his", "her", "its",
        "this", "that", "these", "those", "some", "any", "every", "each", "all", "no",
    }
)


def _is_common_word(word: str, common_words: frozenset[str]) -> bool:
    """Return True if ``word`` (lowercased) is a common English word, digit, or simple inflection."""
    if not word or word.isdigit():
        return True
    if word in common_words:
        return True
    if word.endswith("'s") and word[:-2] in common_words:
        return True
    if len(word) >= 4:
        if word.endswith("s") and word[:-1] in common_words:
            return True
        if word.endswith("es") and word[:-2] in common_words:
            return True
        if word.endswith("ies") and (word[:-3] + "y") in common_words:
            return True
        if word.endswith("ed") and (word[:-2] in common_words or word[:-1] in common_words):
            return True
        if word.endswith("ing") and (word[:-3] in common_words or (word[:-3] + "e") in common_words):
            return True
        if word.endswith("er") and (word[:-2] in common_words or word[:-1] in common_words):
            return True
        if word.endswith("est") and (word[:-3] in common_words or word[:-2] in common_words):
            return True
        if word.endswith("ly") and word[:-2] in common_words:
            return True
    return False


def _needs_exact_case(surface: str, common_words: frozenset[str]) -> bool:
    """Return True when a cased surface string should require exact case under ``tiered_case=True``.

    Rules (Phase R21c):
      - Lowercase specialist terms (``surface == surface.lower()``) and punctuation-qualified
        technical symbols (``a.b``, ``a::b``, ``a->b``, ``foo_bar``) match case-insensitively.
      - Single-word cased titles (including CamelCase like ``'GeneRally'`` and ``'Occupation'``)
        REQUIRE exact case match so lowercase prose never false-triggers.
      - Two-word determiner titles (``'The Chicken'``, ``'The Fossil'``, ``'Your Computer'``)
        REQUIRE exact case match.
      - Multi-word cased titles where EVERY token is a common English word / inflection
        (e.g. ``'New World'``, ``'The Office'``, ``'Common Law'``, ``'The Boys'``, ``'The Greatest'``)
        REQUIRE exact case match.
      - Unambiguous multi-word proper names (e.g. ``'Brice Dulin'``, ``'Francisco Silvela'``)
        match case-insensitively so lowercase user queries still fire!
    """
    if surface == surface.lower():
        return False
    if not any(ch.isspace() for ch in surface) and any(tok in surface for tok in (".", "::", "->", "_")):
        return False
    words = surface.split()
    if len(words) < 2:
        return True
    cleaned = [w.strip(".,;:'\"-()[]").lower() for w in words]
    if len(cleaned) == 2 and cleaned[0] in _TIERED_DETERMINERS:
        return True
    return all(_is_common_word(cw, common_words) for cw in cleaned)


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


@dataclass(frozen=True)
class SubjectMatch:
    """One recognized bank entity span inside a prompt."""

    start: int
    end: int
    surface: str
    subject: str


class SubjectMatcher:
    """Fast Aho-Corasick matcher for banked subject strings and aliases.

    Supports three case modes:
      - ``case_sensitive=False`` (default): full case-insensitive matching.
      - ``case_sensitive=True``: strict exact-case matching on every entry.
      - ``tiered_case=True`` (Phase R21c): unambiguous multi-word proper names match
        case-insensitively (rescuing lowercase user queries like ``'brice dulin'``),
        while single-word cased titles (``'Occupation'``, ``'Switch'``) and all-common-word
        multi-word titles (``'New World'``, ``'The Office'``) require exact case match.

    Uses ``pyahocorasick`` automatically when installed (for 1M+ tries), falling back
    transparently to a zero-dependency pure-Python Aho-Corasick trie.
    """

    def __init__(
        self,
        subjects: Sequence[str],
        *,
        aliases: Mapping[str, str] | None = None,
        case_sensitive: bool = False,
        tiered_case: bool = False,
        common_words: frozenset[str] | set[str] | Sequence[str] | None = None,
        min_length: int = 3,
        denylist: frozenset[str] | set[str] | Sequence[str] | None = DEFAULT_COMMON_STOPWORDS,
        require_word_boundaries: bool = True,
        backend: Literal["auto", "python", "ahocorasick"] = "auto",
    ) -> None:
        self.case_sensitive = bool(case_sensitive)
        self.tiered_case = bool(tiered_case) and not self.case_sensitive
        self.min_length = max(1, int(min_length))
        self.require_word_boundaries = bool(require_word_boundaries)
        self._deny = frozenset(w.lower() for w in denylist) if denylist is not None else frozenset()
        self._common = (
            TIERED_COMMON_WORDS
            if common_words is None
            else frozenset(w.lower() for w in common_words)
        )

        # Build normalized surface -> (canonical_subject, required_exact_surface_or_None)
        canonical_set: set[str] = set()
        patterns: dict[str, tuple[str, str | None]] = {}
        self.skipped_short = 0
        self.skipped_denylist = 0
        self.num_case_sensitive_patterns = 0
        self.num_case_insensitive_patterns = 0

        def _register(surface_raw: str, canonical_raw: str) -> None:
            surf = _norm_ws(surface_raw)
            canon = _norm_ws(canonical_raw)
            if not surf or not canon:
                return
            if len(surf) < self.min_length:
                self.skipped_short += 1
                return
            if surf.lower() in self._deny:
                self.skipped_denylist += 1
                return
            key = surf if self.case_sensitive else surf.lower()
            req_exact = surf if (self.tiered_case and _needs_exact_case(surf, self._common)) else None
            # Prefer exact canonical subject over alias if key collides; if two variants collide
            # under tiered_case and one is case-insensitive, preserve case-insensitive matching.
            if key not in patterns:
                patterns[key] = (canon, req_exact)
            else:
                prev_canon, prev_req = patterns[key]
                merged_req = (
                    None
                    if (prev_req is None or req_exact is None)
                    else (req_exact if surf == canon else prev_req)
                )
                merged_canon = canon if surf == canon else prev_canon
                patterns[key] = (merged_canon, merged_req)

        for s in subjects:
            c = _norm_ws(s)
            if c:
                canonical_set.add(c)
                _register(c, c)
        if aliases:
            for alias, target in aliases.items():
                t = _norm_ws(target)
                if t in canonical_set:
                    _register(alias, t)

        self.num_canonical_subjects = len(canonical_set)
        self.num_patterns = len(patterns)
        self.num_reachable_subjects = len({canon for canon, _ in patterns.values()})
        for _, req_exact in patterns.values():
            if self.case_sensitive or req_exact is not None:
                self.num_case_sensitive_patterns += 1
            else:
                self.num_case_insensitive_patterns += 1

        # Select backend: optional C-extension pyahocorasick or zero-dependency pure-Python trie
        self._ac_automaton: Any = None
        self.backend_name: str = "python"
        if backend in ("auto", "ahocorasick"):
            try:
                import ahocorasick  # type: ignore[import-not-found]

                auto = ahocorasick.Automaton()
                for pat, (canon, req_exact) in patterns.items():
                    auto.add_word(pat, (len(pat), canon, req_exact))
                if patterns:
                    auto.make_automaton()
                self._ac_automaton = auto
                self.backend_name = "ahocorasick"
            except ImportError:
                if backend == "ahocorasick":
                    raise ImportError(
                        "backend='ahocorasick' requires `pyahocorasick`. Install with: pip install pyahocorasick"
                    )

        self._children: list[dict[str, int]] = []
        self._fail: list[int] = []
        self._out: list[list[tuple[int, str, str | None]]] = []
        if self._ac_automaton is None:
            # Pure-Python Aho-Corasick trie
            self._children = [{}]
            self._fail = [0]
            self._out = [[]]  # (pattern_len, canonical_subject, required_exact_surface_or_None)

            for pat, (canon, req_exact) in patterns.items():
                state = 0
                for ch in pat:
                    nxt = self._children[state].get(ch)
                    if nxt is None:
                        nxt = len(self._children)
                        self._children[state][ch] = nxt
                        self._children.append({})
                        self._fail.append(0)
                        self._out.append([])
                    state = nxt
                self._out[state].append((len(pat), canon, req_exact))

            # BFS to populate failure links and propagate outputs
            q: deque[int] = deque()
            for ch, nxt in self._children[0].items():
                self._fail[nxt] = 0
                q.append(nxt)
            while q:
                r = q.popleft()
                for ch, u in self._children[r].items():
                    q.append(u)
                    v = self._fail[r]
                    while v != 0 and ch not in self._children[v]:
                        v = self._fail[v]
                    self._fail[u] = self._children[v].get(ch, 0)
                    if self._out[self._fail[u]]:
                        self._out[u].extend(self._out[self._fail[u]])

    def find_all(self, text: str) -> list[SubjectMatch]:
        """Return all non-overlapping longest matches in ``text`` in left-to-right order."""
        if not text or self.num_patterns == 0:
            return []

        # Collapse multi-whitespace internally while preserving char offsets back to original text
        # Fast path: scan directly if no double-whitespace / newlines
        if "  " not in text and "\t" not in text and "\n" not in text:
            scan_str = text if self.case_sensitive else text.lower()
            orig_index = None
        else:
            # Map collapsed single-space string positions back to original indices
            chars: list[str] = []
            idx_map: list[int] = []
            in_ws = False
            for i, ch in enumerate(text):
                if ch.isspace():
                    if not in_ws and chars:
                        chars.append(" ")
                        idx_map.append(i)
                        in_ws = True
                else:
                    chars.append(ch if self.case_sensitive else ch.lower())
                    idx_map.append(i)
                    in_ws = False
            if chars and chars[-1] == " ":
                chars.pop()
                idx_map.pop()
            scan_str = "".join(chars)
            orig_index = idx_map

        raw_hits: list[SubjectMatch] = []
        n_scan = len(scan_str)

        def _maybe_append(pos: int, pat_len: int, canon: str, req_exact: str | None) -> None:
            st = pos - pat_len + 1
            en = pos + 1
            if self.require_word_boundaries:
                if st > 0 and _is_word_char(scan_str[st - 1]) and _is_word_char(scan_str[st]):
                    return
                if en < n_scan and _is_word_char(scan_str[en]) and _is_word_char(scan_str[en - 1]):
                    return
            if orig_index is None:
                o_st, o_en = st, en
            else:
                o_st = orig_index[st]
                o_en = orig_index[en - 1] + 1
            surf = text[o_st:o_en]
            if req_exact is not None:
                surf_cmp = surf if orig_index is None else _norm_ws(surf)
                if surf_cmp != req_exact:
                    return
            raw_hits.append(SubjectMatch(o_st, o_en, surf, canon))

        if self._ac_automaton is not None:
            for pos, (pat_len, canon, req_exact) in self._ac_automaton.iter(scan_str):
                _maybe_append(pos, pat_len, canon, req_exact)
        else:
            state = 0
            for pos, ch in enumerate(scan_str):
                while state != 0 and ch not in self._children[state]:
                    state = self._fail[state]
                state = self._children[state].get(ch, 0)
                outs = self._out[state]
                if not outs:
                    continue
                for pat_len, canon, req_exact in outs:
                    _maybe_append(pos, pat_len, canon, req_exact)

        if not raw_hits:
            return []

        # Longest non-overlapping resolution (ties: leftmost start)
        raw_hits.sort(key=lambda m: (-(m.end - m.start), m.start))
        chosen: list[SubjectMatch] = []
        for m in raw_hits:
            if any(not (m.end <= c.start or m.start >= c.end) for c in chosen):
                continue
            chosen.append(m)
        chosen.sort(key=lambda m: m.start)
        return chosen

    def match(self, text: str, *, policy: MentionPolicy = "last") -> SubjectMatch | None:
        """Return a single recognized entity span according to ``policy``."""
        hits = self.find_all(text)
        if not hits:
            return None
        if policy == "last":
            return hits[-1]
        if policy == "first":
            return hits[0]
        if policy == "longest":
            return max(hits, key=lambda m: (m.end - m.start, m.start))
        raise ValueError(f"Unknown mention policy: {policy!r}; expected 'last', 'first', or 'longest'.")

    def stats(self) -> dict[str, Any]:
        return {
            "canonical_subjects": self.num_canonical_subjects,
            "indexed_patterns": self.num_patterns,
            "skipped_short": self.skipped_short,
            "skipped_denylist": self.skipped_denylist,
            "case_sensitive": self.case_sensitive,
            "tiered_case": self.tiered_case,
            "case_sensitive_patterns": self.num_case_sensitive_patterns,
            "case_insensitive_patterns": self.num_case_insensitive_patterns,
            "backend": self.backend_name,
        }


_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bi\s+(?:do\s+not|don't|cannot|can't)\s+(?:know|recall|remember|have\s+(?:any\s+)?information|provide|answer|find|verify)\b",
        r"\bi(?:'m|\s+am)\s+(?:not\s+(?:sure|certain|familiar|aware)|sorry,?\s+i|unable\s+to)\b",
        r"\b(?:no\s+information|not\s+enough\s+information|unclear|unknown)\s+(?:about|on|regarding|available)\b",
        r"\bas\s+an\s+ai\b",
    )
)


def is_abstention(text: str) -> bool:
    """Return True if a chat response expresses refusal or lack of knowledge."""
    if not text or not text.strip():
        return True
    return any(pat.search(text) is not None for pat in _ABSTENTION_PATTERNS)


def is_qualified_symbol(surface: str) -> bool:
    """Return True for lexically unambiguous technical identifiers (e.g. ``a.b``, ``a::b``, ``foo_bar``, ``BRCA1``)."""
    s = surface.strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    if "." in s or "::" in s or "->" in s or "_" in s:
        return True
    n_upper = sum(1 for ch in s if ch.isupper())
    has_lower = any(ch.islower() for ch in s)
    has_digit = any(ch.isdigit() for ch in s)
    # Hyphenated tech names (QK-Norm, ZeRO-3, CRISPR-Cas9, SARS-CoV-2) while excluding everyday X-ray/T-shirt/U-turn
    if "-" in s and (n_upper >= 2 or (n_upper >= 1 and has_digit)):
        return True
    # Multi-hump CamelCase (e.g. FlashAttention, MappingProxyType)
    if n_upper >= 2 and has_lower:
        return True
    # All-caps alphanumeric gene/tech identifiers (e.g. BRCA1, TP53) while rejecting short CO2/H2O/A1
    if len(s) >= 4 and s.isascii() and s.isalnum() and not has_lower and n_upper >= 2 and has_digit:
        return True
    return False


def _fit_whitened_lda(
    H_pos: NDArray[np.float32],
    H_neg: NDArray[np.float32],
    *,
    ridge: float = 0.20,
) -> tuple[NDArray[np.float32], float]:
    """Closed-form whitened Fisher LDA separating ``H_pos`` (in-domain) from ``H_neg`` (out-of-domain)."""
    pos = np.asarray(H_pos, dtype=np.float64)
    neg = np.asarray(H_neg, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching width, got {pos.shape} and {neg.shape}")
    mu_pos = pos.mean(axis=0)
    mu_neg = neg.mean(axis=0)
    xc_pos = pos - mu_pos
    xc_neg = neg - mu_neg
    n_tot = max(1, len(pos) + len(neg) - 2)
    cov = (xc_pos.T @ xc_pos + xc_neg.T @ xc_neg) / float(n_tot)
    mean_var = float(np.trace(cov) / max(1, cov.shape[0]))
    reg = max(1e-6, float(ridge) * max(mean_var, 1e-6))
    cov.flat[:: cov.shape[0] + 1] += reg
    w = np.linalg.solve(cov, mu_pos - mu_neg)
    norm = float(np.linalg.norm(w))
    if norm > 1e-12:
        w = w / norm
    mid = 0.5 * (mu_pos + mu_neg)
    bias = -float(np.dot(w, mid))
    return w.astype(np.float32), bias


@dataclass(frozen=True)
class ContextGateDecision:
    """Result of evaluating a candidate ``SubjectMatch`` against live hidden state(s)."""

    match: SubjectMatch
    accepted: bool
    score: float
    reason: str


class ContextGatedMatcher:
    """Two-stage polysemy-safe entity matcher: Aho-Corasick candidates + live hidden-state context gate.

    Solves false-positive triggers on polysemous domain terms (e.g., ``map``, ``yield``,
    ``Transformer``, ``Adam``, ``compile``, ``Session``) by gating lexical candidate spans
    with a closed-form whitened LDA domain detector and/or per-entity prototypes computed
    from the recipient's own residual stream at the matched token.
    """

    def __init__(
        self,
        matcher: SubjectMatcher,
        *,
        domain_weight: ArrayLike | None = None,
        domain_bias: float = 0.0,
        entity_weights: Mapping[str, tuple[ArrayLike, float]] | None = None,
        always_accept_qualified: bool = True,
        default_threshold: float = 0.0,
    ) -> None:
        self.matcher = matcher
        self.domain_weight: NDArray[np.float32] | None = (
            np.asarray(domain_weight, dtype=np.float32).reshape(-1) if domain_weight is not None else None
        )
        self.domain_bias = float(domain_bias)
        self.entity_weights: dict[str, tuple[NDArray[np.float32], float]] = {}
        if entity_weights:
            for subj, (w, b) in entity_weights.items():
                self.entity_weights[str(subj)] = (np.asarray(w, dtype=np.float32).reshape(-1), float(b))
        self.always_accept_qualified = bool(always_accept_qualified)
        self.default_threshold = float(default_threshold)

    @classmethod
    def fit_domain_gate(
        cls,
        matcher: SubjectMatcher,
        H_in_domain: ArrayLike,
        H_out_domain: ArrayLike,
        *,
        ridge: float = 0.20,
        always_accept_qualified: bool = True,
        default_threshold: float = 0.0,
    ) -> ContextGatedMatcher:
        """Fit a domain-level whitened LDA gate separating in-domain vs. general-prose states."""
        w, b = _fit_whitened_lda(
            np.asarray(H_in_domain, dtype=np.float32),
            np.asarray(H_out_domain, dtype=np.float32),
            ridge=ridge,
        )
        return cls(
            matcher,
            domain_weight=w,
            domain_bias=b,
            always_accept_qualified=always_accept_qualified,
            default_threshold=default_threshold,
        )

    def fit_entity_prototypes(
        self,
        subjects: Sequence[str],
        H_entities: ArrayLike,
        H_background: ArrayLike,
        *,
        ridge: float = 0.20,
    ) -> ContextGatedMatcher:
        """Fit closed-form whitened LDA detectors per entity against shared background states."""
        H_ent = np.asarray(H_entities, dtype=np.float64)
        H_bg = np.asarray(H_background, dtype=np.float64)
        if H_ent.ndim != 2 or len(subjects) != H_ent.shape[0]:
            raise ValueError("subjects length must match H_entities rows")
        mu_bg = H_bg.mean(axis=0)
        xc_bg = H_bg - mu_bg
        cov = (xc_bg.T @ xc_bg) / float(max(1, len(H_bg) - 1))
        mean_var = float(np.trace(cov) / max(1, cov.shape[0]))
        cov.flat[:: cov.shape[0] + 1] += max(1e-6, float(ridge) * max(mean_var, 1e-6))

        diffs = (H_ent - mu_bg[None, :]).T  # (d, K)
        W = np.linalg.solve(cov, diffs).T  # (K, d)
        norms = np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        W = W / norms
        mids = 0.5 * (H_ent + mu_bg[None, :])
        biases = -(W * mids).sum(axis=1)

        for s, w_i, b_i in zip(subjects, W, biases):
            self.entity_weights[str(s)] = (w_i.astype(np.float32), float(b_i))
        return self

    def score_domain(self, h: ArrayLike) -> float:
        """Return signed domain-context margin (> 0 favors in-domain)."""
        if self.domain_weight is None:
            raise ValueError("No domain_weight fitted on this ContextGatedMatcher.")
        v = np.asarray(h, dtype=np.float32).reshape(-1)
        return float(np.dot(self.domain_weight, v) + self.domain_bias)

    def score_entity(self, subject: str, h: ArrayLike) -> float | None:
        """Return signed per-entity whitened LDA margin (> 0 favors target entity), or None if absent."""
        entry = self.entity_weights.get(subject)
        if entry is None:
            return None
        w, b = entry
        v = np.asarray(h, dtype=np.float32).reshape(-1)
        return float(np.dot(w, v) + b)

    def decide(
        self,
        match: SubjectMatch,
        h: ArrayLike,
        *,
        mode: ContextGateMode = "hybrid",
        threshold: float | None = None,
    ) -> ContextGateDecision:
        """Decide whether to accept a lexical ``SubjectMatch`` given its live hidden state ``h``."""
        tau = self.default_threshold if threshold is None else float(threshold)
        if mode == "hybrid" and self.always_accept_qualified and is_qualified_symbol(match.surface):
            sc = self.score_domain(h) if self.domain_weight is not None else float("inf")
            return ContextGateDecision(match=match, accepted=True, score=sc, reason="qualified_fastpath")

        if mode == "entity":
            sc_e = self.score_entity(match.subject, h)
            if sc_e is not None:
                return ContextGateDecision(
                    match=match, accepted=(sc_e >= tau), score=sc_e, reason="entity_lda"
                )
            if self.domain_weight is not None:
                sc_d = self.score_domain(h)
                return ContextGateDecision(
                    match=match, accepted=(sc_d >= tau), score=sc_d, reason="domain_fallback"
                )
            return ContextGateDecision(match=match, accepted=True, score=0.0, reason="no_gate")

        if mode in ("domain", "hybrid"):
            if self.domain_weight is not None:
                sc_d = self.score_domain(h)
                return ContextGateDecision(
                    match=match, accepted=(sc_d >= tau), score=sc_d, reason="domain_lda"
                )
            sc_e = self.score_entity(match.subject, h)
            if sc_e is not None:
                return ContextGateDecision(
                    match=match, accepted=(sc_e >= tau), score=sc_e, reason="entity_fallback"
                )
            return ContextGateDecision(match=match, accepted=True, score=0.0, reason="no_gate")

        raise ValueError(f"Unknown context gate mode: {mode!r}; expected 'domain', 'entity', or 'hybrid'.")

    def filter_matches(
        self,
        matches: Sequence[SubjectMatch],
        hidden_states: Sequence[ArrayLike],
        *,
        mode: ContextGateMode = "hybrid",
        threshold: float | None = None,
    ) -> list[ContextGateDecision]:
        """Evaluate every candidate match against its corresponding live hidden state."""
        if len(matches) != len(hidden_states):
            raise ValueError(f"matches ({len(matches)}) and hidden_states ({len(hidden_states)}) length mismatch")
        return [self.decide(m, h, mode=mode, threshold=threshold) for m, h in zip(matches, hidden_states)]

    def save_gate(self, path: str | Path) -> Path:
        """Persist fitted domain/entity gate weights to a portable ``.npz`` archive."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "context_gate_kind": np.array("whitened_lda_v1"),
            "always_accept_qualified": np.array(int(self.always_accept_qualified), dtype=np.int32),
            "default_threshold": np.array(self.default_threshold, dtype=np.float32),
            "domain_bias": np.array(self.domain_bias, dtype=np.float32),
            "has_domain": np.array(int(self.domain_weight is not None), dtype=np.int32),
        }
        if self.domain_weight is not None:
            payload["domain_weight"] = self.domain_weight.astype(np.float32)
        if self.entity_weights:
            subjs = sorted(self.entity_weights.keys())
            payload["entity_subjects"] = np.array(subjs)
            payload["entity_weights"] = np.stack([self.entity_weights[s][0] for s in subjs], axis=0)
            payload["entity_biases"] = np.array([self.entity_weights[s][1] for s in subjs], dtype=np.float32)
        np.savez(out, **payload)
        return out

    @classmethod
    def load_gate(cls, path: str | Path, matcher: SubjectMatcher) -> ContextGatedMatcher:
        """Reload persisted gate weights onto a ``SubjectMatcher``."""
        with np.load(path, allow_pickle=False) as d:
            has_dom = bool(int(d["has_domain"]))
            dom_w = d["domain_weight"].astype(np.float32) if has_dom else None
            dom_b = float(d["domain_bias"])
            ent_map: dict[str, tuple[NDArray[np.float32], float]] = {}
            if "entity_subjects" in d.files:
                for s, w_i, b_i in zip(d["entity_subjects"].tolist(), d["entity_weights"], d["entity_biases"]):
                    ent_map[str(s)] = (w_i.astype(np.float32), float(b_i))
            return cls(
                matcher,
                domain_weight=dom_w,
                domain_bias=dom_b,
                entity_weights=ent_map,
                always_accept_qualified=bool(int(d["always_accept_qualified"])),
                default_threshold=float(d["default_threshold"]),
            )
