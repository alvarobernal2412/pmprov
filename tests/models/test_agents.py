import subprocess
import sys
from pathlib import Path

from models.agents import Agent, AgentType

ROOT = Path(__file__).resolve().parents[2]


def test_ai_agent_type_value():
    assert AgentType.AI.value == "ai"
    assert AgentType("ai") is AgentType.AI


def test_ai_agent_carries_model_info():
    agent = Agent(agent_id="a", agent_type=AgentType.AI, name="n", model="m",
                  config={"effort": "high"})
    assert (agent.name, agent.model, agent.config) == ("n", "m", {"effort": "high"})


def test_human_agent_defaults_unchanged():
    agent = Agent(agent_id="u", agent_type=AgentType.HUMAN)
    assert agent.name is None
    assert agent.model is None
    assert agent.config == {}


def test_config_default_is_not_shared():
    a = Agent(agent_id="a", agent_type=AgentType.AI)
    b = Agent(agent_id="b", agent_type=AgentType.AI)
    a.config["x"] = 1
    assert b.config == {}


def test_no_pydantic_warning():
    code = (
        "from models.agents import Agent, AgentType;"
        "Agent(agent_id='a', agent_type=AgentType.AI, name='n', model='m', config={'k': 1})"
    )
    result = subprocess.run([sys.executable, "-W", "error", "-c", code],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
