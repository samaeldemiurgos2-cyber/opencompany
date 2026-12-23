"""Helpers for the MCP server tests: an employee the owner can talk to, and
the employee answering a run as its workflow would."""

from __future__ import annotations

import asyncio

from models.database import AgentTeam, TeamMember, WorkflowControlExecution
from services.agent_instances import AgentInstanceService
from services.chat import ledger
from tests.services.agent_instances.test_store import spawn, take_turn, talk_message


def talk_graph(workflow_id: str, *, owner: str, reply: bool = True) -> dict:
    """A graph the owner can talk to: chat trigger, agent, Reply in Chat."""
    trigger, agent, answer_node = (f"{workflow_id}:chatTrigger:1", f"{workflow_id}:aiAgent:1", f"{workflow_id}:chatReply:1")

    def node(node_id, node_type, label):
        return {"id": node_id, "type": node_type, "position": {"x": 0, "y": 0}, "data": {"label": label}}

    nodes = [node(trigger, "chatTrigger", "Chat"), node(agent, "aiAgent", "Agent")]
    edges = [{"id": "e1", "source": trigger, "target": agent}]
    if reply:
        nodes.append(node(answer_node, "chatReply", "Reply in Chat"))
        edges.append({"id": "e2", "source": agent, "target": answer_node})
    return {"nodes": nodes, "edges": edges, "owner_id": owner}


async def employee(database, workflow_id: str, name: str, *, owner: str = "alice", status: str | None = "running", reply: bool = True) -> None:
    """A saved employee, with a live generation unless ``status`` is None."""
    data = talk_graph(workflow_id, owner=owner, reply=reply)
    assert await database.save_workflow(workflow_id, name, f"{name.replace(' ', '_')}_{workflow_id}", data)
    if status is None:
        return
    async with database.get_session() as session:
        session.add(
            WorkflowControlExecution(
                id=f"{workflow_id}-1",
                workflow_id=workflow_id,
                generation=1,
                execution_id=f"gen-{workflow_id}",
                root_execution_id=f"gen-{workflow_id}",
                graph_hash="0" * 64,
                graph_snapshot=data,
                status=status,
                idempotency_key=f"k-{workflow_id}",
            )
        )
        await session.commit()


async def live_run(database, workflow_id: str):
    """The run a message just started, once it is admitted."""
    for _ in range(500):
        run = await ledger.lane_run(database, workflow_id)
        if run is not None:
            return run
        await asyncio.sleep(0.01)
    raise AssertionError("no run was admitted")


async def answer(database, run_id: str, text: str | None = "Booked for Saturday.", **finish) -> None:
    """The employee answers the run, as its workflow would."""
    run = await ledger.start_run(database, run_id=run_id, temporal_workflow_id="tw", temporal_run_id="tr")
    if text is not None:
        await ledger.post_reply(database, run=run, node_id="n", text=text, execution_id=run.run_key)
    await ledger.finish_run(database, run_id=run_id, temporal_workflow_id="tw", temporal_run_id="tr", **({"success": True} | finish))


async def assigns_work(database, workflow_id: str, run_id: str, first_answer: str):
    """An AI Employee that answers first gives the message to its team and
    ends the run with ``first_answer``: the store, and the ids of the lead
    and of the teammate with the work."""
    team = f"team-{workflow_id}"
    async with database.reserved_session() as session:
        session.add(AgentTeam(id=team, workflow_id=workflow_id, team_lead_node_id="lead", execution_id=f"gen-{workflow_id}"))
        session.add(TeamMember(team_id=team, agent_node_id="lead", agent_type="ai_employee", role="team_lead"))
        session.add(TeamMember(team_id=team, agent_node_id="worker", agent_type="aiAgent", role="teammate"))
        await session.commit()
    store = AgentInstanceService(database)
    scope = dict(
        workflow_id=workflow_id, generation=1, team_id=team, job_id=team, execution_id=f"gen-{workflow_id}", lead_node_id="lead"
    )
    lead = (await talk_message(store, scope, "The message", run_id))["id"]

    async def assign(run):
        return await spawn(store, {**scope, "agent_instance_id": lead, "agent_run_id": run["run_id"]})

    _, _, spawned = await take_turn(store, lead, "talk", first_answer, during=assign)
    await answer(database, run_id, text=first_answer)
    return store, lead, spawned["agent"]["id"]
