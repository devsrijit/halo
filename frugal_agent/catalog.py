"""The vocabulary of the practice world: entity names, the fields of each store, the default of each field, the
question texts and the system prompt."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    """A workspace field with a conventional value. A reader can guess ``default`` from the question alone."""

    name: str
    default: str
    alternatives: tuple[str, ...]


ADJECTIVES = (
    "amber",
    "brisk",
    "cobalt",
    "copper",
    "crimson",
    "dusty",
    "ember",
    "frosty",
    "golden",
    "hollow",
    "indigo",
    "ivory",
    "jade",
    "lunar",
    "mellow",
    "nimble",
    "onyx",
    "quiet",
    "rustic",
    "silver",
    "solar",
    "tidal",
    "velvet",
    "willow",
)
NOUNS = (
    "anchor",
    "atlas",
    "beacon",
    "bridge",
    "canyon",
    "cipher",
    "compass",
    "courier",
    "falcon",
    "garden",
    "harbor",
    "junction",
    "lantern",
    "ledger",
    "meadow",
    "orchard",
    "parcel",
    "quarry",
    "relay",
    "signal",
    "summit",
    "thicket",
    "voyage",
    "window",
)
DOMAINS = ("analytics", "billing", "identity", "messaging", "payments", "search")
TEAMS = ("core", "data", "growth", "platform", "security", "support")

CONFIG_FIELDS = (
    Field("port", "8080", ("3000", "8000", "8081", "8443", "9000")),
    Field("log_level", "info", ("debug", "error", "warning")),
    Field("debug", "false", ("true",)),
    Field("timeout_seconds", "30", ("10", "45", "60", "120")),
    Field("max_retries", "3", ("0", "1", "5", "10")),
)
# A config key that holds the id of a record, and the table of that record.
CONFIG_REFERENCES = {"database": "databases", "owner": "users"}
CONFIG_KEYS = (*(field.name for field in CONFIG_FIELDS), *CONFIG_REFERENCES)

SETTING_FIELDS = (
    Field("timezone", "UTC", ("America/New_York", "Asia/Kolkata", "Asia/Tokyo", "Europe/Berlin")),
    Field("encoding", "utf-8", ("ascii", "cp1252", "latin-1", "utf-16")),
    Field("tls_verify", "true", ("false",)),
    Field("default_branch", "main", ("develop", "master", "trunk")),
)

ENGINE_LABELS = {"postgres": "Postgres", "mysql": "MySQL", "redis": "Redis", "mongodb": "MongoDB"}
DATABASE_PORTS = {
    "postgres": Field("port", "5432", ("5433", "5434", "6432", "15432")),
    "mysql": Field("port", "3306", ("3307", "3308", "13306")),
    "redis": Field("port", "6379", ("6380", "6381", "16379")),
    "mongodb": Field("port", "27017", ("27018", "27019", "37017")),
}
DATABASE_REGION = Field("region", "us-east-1", ("ap-southeast-1", "eu-central-1", "eu-west-1", "us-west-2"))
USER_LOCALE = Field("locale", "en-US", ("de-DE", "en-GB", "fr-FR", "ja-JP"))

TABLE_COLUMNS = {"databases": ("engine", "port", "region"), "users": ("team", "locale")}
ID_PREFIXES = {"databases": "db", "users": "u"}

# Question texts by family. Each family has two wordings; the generator picks one per task.
QUESTIONS = {
    "setting.timezone": (
        "Which timezone is the `{service}` service set to in the settings store?",
        "What is `{key}` set to in the settings store?",
    ),
    "setting.encoding": (
        "Which text encoding is the `{service}` service set to in the settings store?",
        "What is `{key}` set to in the settings store?",
    ),
    "setting.tls_verify": (
        "What is the `tls_verify` setting of the `{service}` service in the settings store?",
        "What is `{key}` set to in the settings store?",
    ),
    "setting.default_branch": (
        "Which default branch does the settings store give for the `{service}` service?",
        "What is `{key}` set to in the settings store?",
    ),
    "record.databases.port": (
        "Which port does the {engine} database `{record_id}` listen on?",
        "What is the `port` of the {engine} database `{record_id}` in the `databases` table?",
    ),
    "record.databases.region": (
        "In which region is the database `{record_id}` deployed?",
        "What is the `region` of the record `{record_id}` in the `databases` table?",
    ),
    "record.users.locale": (
        "What is the locale of the user `{record_id}`?",
        "What is the `locale` of the record `{record_id}` in the `users` table?",
    ),
    "config.port": (
        "Which port does the `{service}` service listen on?",
        "What is `port` set to in the config file of the `{service}` service?",
    ),
    "config.log_level": (
        "Which log level does the config file of the `{service}` service set?",
        "What is `log_level` set to in the config file of the `{service}` service?",
    ),
    "config.debug": (
        "Is debug mode on for the `{service}` service? Give the value of `debug` in its config file.",
        "What is `debug` set to in the config file of the `{service}` service?",
    ),
    "config.timeout_seconds": (
        "What is the request timeout of the `{service}` service, in seconds?",
        "What is `timeout_seconds` set to in the config file of the `{service}` service?",
    ),
    "config.max_retries": (
        "How many retries does the `{service}` service allow?",
        "What is `max_retries` set to in the config file of the `{service}` service?",
    ),
    "hop.databases.port": (
        "Which port does the {engine} database of the `{service}` service listen on?",
        "The `{service}` service uses one {engine} database. Which port does that database listen on?",
    ),
    "hop.databases.region": (
        "In which region is the database of the `{service}` service deployed?",
        "The `{service}` service uses one database. What is the region of that database?",
    ),
    "hop.users.locale": (
        "What is the locale of the user who owns the `{service}` service?",
        "Find the owner of the `{service}` service. What is the locale of that user?",
    ),
}

ANSWER_MARKER = "ANSWER:"

SYSTEM_PROMPT = f"""You answer questions about a project workspace. Use the tools to look up what you need.

Workspace layout:
- Each service has a config file at services/<service>/config.yaml. Its keys are {", ".join(CONFIG_KEYS)}. \
The key database holds a database id. The key owner holds a user id.
- The settings store holds runtime settings. A key has the form <service>.<name>. The names are \
{", ".join(field.name for field in SETTING_FIELDS)}.
- The table databases has one record for each database id. Its columns are {", ".join(TABLE_COLUMNS["databases"])}.
- The table users has one record for each user id. Its columns are {", ".join(TABLE_COLUMNS["users"])}.

When you know the answer, reply with one line in this form and nothing else:
{ANSWER_MARKER} <value>"""
