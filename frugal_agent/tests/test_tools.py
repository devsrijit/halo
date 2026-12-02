"""The tools: schemas, costs, outputs on a small workspace, and the refusal of invalid calls."""

import pytest

from frugal_agent.tools import INVALID_CALL_COST, TOOLS, TOOLS_BY_NAME, ToolCall, ToolResult, run_tool
from frugal_agent.worlds import CONFIG_STORE, RECORD_STORE, SETTING_STORE, Target, World

WORLD = World(
    configs={
        "amber-atlas": {
            "port": "8080",
            "log_level": "info",
            "debug": "false",
            "timeout_seconds": "30",
            "max_retries": "3",
            "database": "db-0001",
            "owner": "u-0001",
        }
    },
    docs={"README.md": "# Workspace\n", "services/amber-atlas/README.md": "# amber-atlas\n"},
    settings={"amber-atlas.timezone": "UTC", "amber-atlas.encoding": "latin-1"},
    tables={
        "databases": {
            "db-0002": {"engine": "redis", "port": "6379", "region": "eu-west-1"},
            "db-0001": {"region": "us-east-1", "engine": "postgres", "port": "5433"},
        },
        "users": {"u-0001": {"team": "core", "locale": "en-US"}},
    },
)
CONFIG_TEXT = "port: 8080\nlog_level: info\ndebug: false\ntimeout_seconds: 30\nmax_retries: 3\ndatabase: db-0001\nowner: u-0001\n"


def output_of(name: str, **arguments) -> str:
    result = run_tool(WORLD, ToolCall(name, arguments))
    assert result.valid
    assert result.cost == TOOLS_BY_NAME[name].cost
    return result.output


def test_schemas_have_the_openai_function_call_form():
    for tool in TOOLS:
        schema = tool.openai_schema()
        assert schema["type"] == "function"
        function = schema["function"]
        assert function["name"] == tool.name
        assert function["description"]
        assert function["parameters"]["type"] == "object"
        properties = function["parameters"]["properties"]
        assert list(properties) == [parameter.name for parameter in tool.parameters]
        assert all(prop["type"] == "string" and prop["description"] for prop in properties.values())
        assert set(function["parameters"]["required"]) <= set(properties)
    assert len({tool.name for tool in TOOLS}) == len(TOOLS)


def test_table_parameter_lists_the_tables():
    schema = TOOLS_BY_NAME["get_record"].openai_schema()["function"]["parameters"]
    assert schema["properties"]["table"]["enum"] == ["databases", "users"]
    assert schema["required"] == ["table", "record_id"]
    assert TOOLS_BY_NAME["list_files"].openai_schema()["function"]["parameters"]["required"] == []


def test_a_scan_costs_more_than_a_file_read_and_a_file_read_more_than_a_lookup():
    cost = {tool.name: tool.cost for tool in TOOLS}
    lookups = {cost["get_setting"], cost["get_record"], cost["list_files"]}
    scans = {cost["search_files"], cost["dump_settings"], cost["dump_table"]}
    assert max(lookups) < cost["read_file"] < min(scans)
    assert min(cost.values()) >= 1


def test_get_setting_returns_one_key_or_names_the_miss():
    assert output_of("get_setting", key="amber-atlas.encoding") == "amber-atlas.encoding = latin-1"
    assert output_of("get_setting", key="amber-atlas.port") == "No setting has the key 'amber-atlas.port'."


def test_get_record_returns_the_columns_in_table_order_or_names_the_miss():
    assert output_of("get_record", table="databases", record_id="db-0001") == (
        "id: db-0001, engine: postgres, port: 5433, region: us-east-1"
    )
    assert output_of("get_record", table="users", record_id="db-0001") == (
        "The table 'users' has no record with the id 'db-0001'."
    )


def test_dump_tools_return_every_entry_in_key_order():
    assert output_of("dump_settings") == "amber-atlas.encoding = latin-1\namber-atlas.timezone = UTC"
    assert output_of("dump_table", table="databases") == (
        "id: db-0001, engine: postgres, port: 5433, region: us-east-1\n"
        "id: db-0002, engine: redis, port: 6379, region: eu-west-1"
    )


def test_file_tools_list_read_and_search():
    paths = "README.md\nservices/amber-atlas/README.md\nservices/amber-atlas/config.yaml"
    assert output_of("list_files") == paths
    assert output_of("list_files", directory="services/") == paths.split("\n", 1)[1]
    assert output_of("list_files", directory="serv") == "No file is under 'serv'."
    assert output_of("read_file", path="services/amber-atlas/config.yaml") == CONFIG_TEXT
    assert output_of("read_file", path="config.yaml") == "No file is at 'config.yaml'."
    assert output_of("search_files", query="port") == "services/amber-atlas/config.yaml:1: port: 8080"
    assert output_of("search_files", query="PORT") == "No line in a file contains 'PORT'."


def test_a_number_argument_reads_as_its_text():
    assert run_tool(WORLD, ToolCall("search_files", {"query": 8080})) == ToolResult(
        "services/amber-atlas/config.yaml:1: port: 8080", TOOLS_BY_NAME["search_files"].cost, valid=True
    )


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        (ToolCall("delete_file", {"path": "README.md"}), "No tool has the name 'delete_file'."),
        (ToolCall("get_setting", {}), "get_setting: missing a required argument: 'key'"),
        (ToolCall("get_setting", {"key": None}), "get_setting: missing a required argument: 'key'"),
        (ToolCall("get_setting", {"key": ["a"]}), "get_setting: key must be a string, got list"),
        (ToolCall("get_setting", {"key": "a", "store": "b"}), "get_setting: unknown argument 'store'"),
        (ToolCall("dump_settings", {"prefix": "amber"}), "dump_settings: unknown argument 'prefix'"),
        (
            ToolCall("dump_table", {"table": "services"}),
            "dump_table: table must be one of databases, users, got 'services'",
        ),
    ],
)
def test_an_invalid_call_runs_nothing_and_costs_one_unit(call, reason):
    assert run_tool(WORLD, call) == ToolResult(reason, INVALID_CALL_COST, valid=False)


def test_with_value_changes_one_value_in_a_copy():
    target = Target(RECORD_STORE, ("databases", "db-0001", "port"))
    changed = WORLD.with_value(target, "5432")
    assert changed.value_at(target) == "5432"
    assert WORLD.value_at(target) == "5433"
    assert changed.with_value(target, "5433") == WORLD
    assert World.from_dict(WORLD.to_dict()) == WORLD


def test_world_refuses_a_target_it_does_not_hold():
    with pytest.raises(KeyError):
        WORLD.with_value(Target(SETTING_STORE, ("amber-atlas.tls_verify",)), "true")
    with pytest.raises(ValueError, match="does not take the path"):
        Target(CONFIG_STORE, ("amber-atlas",))
