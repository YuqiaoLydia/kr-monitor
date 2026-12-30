"""Sub-agent with the in-stream K/R monitor.

After every tool call (except ``done``) the sub-agent is asked, in its own message stream, to update two round-scoped states:

    K  accumulated knowledge   (append-only)
    R  remaining requirements  (replaced at every valid update)

The request and the reply stay in the stream, so later turns condition on them. The evolution of R drives termination:

    natural completion   R is empty
    R-stop               R unchanged for `patience` consecutive valid updates
    K-veto               an R-stop is deferred while K is still growing

Which rules are active is set per configuration under ``kr_monitor`` in ``run_conf/agent/*.yaml``.
"""

import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, cast

from langchain_core.messages import AIMessage
from langchain_core.messages.utils import convert_to_openai_messages

from agent_scaling.logger import logger

from .conversation import SubAgentRoundResult
from .mas_subagent import WorkerSubagent


@dataclass
class KRMonitorConfig:
    natural_completion: bool = True  # stop when R is empty
    r_stop: bool = True  # stop when R has not changed for `patience` valid updates
    k_veto: bool = False  # defer an R-stop when K grew at the current update
    patience: int = 3
    min_depth: int = 4  # executed iterations required before an R-stop
    break_on_loop_warning: bool = False  # end the round on a repeated-action warning


def knowledge_update_prompt(K: List[str], R: List[str]) -> str:
    return (
        "[KNOWLEDGE UPDATE]\n"
        "Based on the tool result above, update your knowledge state.\n\n"
        f"Current Known (K): {K if K else 'empty'}\n"
        f"Current Required (R): {R if R else 'not yet initialized — identify what information gaps remain to complete your objective'}\n\n"
        "Respond ONLY in this exact format (two lines, nothing else):\n"
        "K_UPDATE: <comma-separated new facts confirmed from this result, or 'none'>\n"
        "R_REMAINING: <comma-separated specific information gaps still needed, or 'none' if objective is complete>\n"
    )


def parse_knowledge_update(text: str) -> Tuple[List[str], List[str], bool]:
    """Parse a knowledge-update reply by line prefix.

    Returns (new_k, r, r_valid). The update is valid when the R_REMAINING line
    is present and non-blank; ``none`` denotes an empty list.
    """
    new_k: List[str] = []
    r: List[str] = []
    r_valid = False
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.upper().startswith("K_UPDATE:"):
            val = line[len("K_UPDATE:") :].strip()
            if val != "" and val.lower() != "none":
                new_k = [x.strip() for x in val.split(",") if x.strip()]
        elif line.upper().startswith("R_REMAINING:"):
            val = line[len("R_REMAINING:") :].strip()
            if val == "":
                continue
            r_valid = True
            if val.lower() != "none":
                r = [x.strip() for x in val.split(",") if x.strip()]
    return new_k, r, r_valid


class KRState:
    """K/R state and termination adjudication for one sub-agent in one round."""

    def __init__(self, config: KRMonitorConfig, agent_id: str):
        self.config = config
        self.agent_id = agent_id
        self.K: List[str] = []
        self.R: List[str] = []
        self.initialized = False  # True after the first valid update
        self.stall = 0
        self.invalid_updates = 0
        self._prev_r: Set[str] = set()
        self._prev_k: Set[str] = set()

    def summary(self) -> str:
        return f"K={len(self.K)} facts | R={len(self.R)} gaps"

    def update(self, text: str, iteration: int) -> Optional[str]:
        """Apply one knowledge-update reply; return the stop type, if any."""
        cfg = self.config
        new_k, r, r_valid = parse_knowledge_update(text)
        self.K.extend(new_k)

        if not r_valid:
            # Keep the previous R and skip adjudication.
            self.invalid_updates += 1
            logger.warning(
                f"Agent {self.agent_id}: invalid knowledge update "
                f"#{self.invalid_updates} at iter {iteration}, keeping previous R. "
                f"Raw: {text[:200]!r}"
            )
        else:
            self.R = r
            curr_r, curr_k = set(self.R), set(self.K)
            # Exact, order-insensitive comparison with the preceding valid state.
            self.stall = self.stall + 1 if curr_r == self._prev_r else 0
            k_grew = curr_k != self._prev_k
            self._prev_r, self._prev_k = curr_r, curr_k

            if iteration + 1 >= cfg.min_depth and self.stall >= cfg.patience:
                if cfg.k_veto and k_grew:
                    logger.info(
                        f"Agent {self.agent_id}: R stalled {self.stall}x "
                        f"BUT K still growing -> VETO, continue at iter {iteration}"
                    )
                elif cfg.r_stop:
                    logger.info(
                        f"Agent {self.agent_id}: R stalled {self.stall}x "
                        f"(>={cfg.patience}) -> STOP at iter {iteration}"
                    )
                    return "r_stagnation"
                else:
                    logger.info(
                        f"Agent {self.agent_id}: R stalled {self.stall}x "
                        f"(R-stop disabled) at iter {iteration}"
                    )
            self.initialized = True

        logger.info(f"Agent {self.agent_id} KU: +{len(new_k)} facts | R={self.R}")

        if self.initialized and not self.R:
            if cfg.natural_completion:
                logger.info(
                    f"Agent {self.agent_id}: R=∅, all gaps resolved, "
                    f"terminating early at iteration {iteration}"
                )
                return "natural_completion"
            logger.info(
                f"Agent {self.agent_id}: R=∅ "
                f"(natural completion disabled) at iter {iteration}"
            )
        return None


class KRWorkerSubagent(WorkerSubagent):
    """Worker sub-agent whose inner loop carries the K/R monitor."""

    def __init__(self, *args, kr_monitor: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.kr_config = KRMonitorConfig(**(kr_monitor or {}))

    def _new_round_state(self) -> Any:
        return KRState(self.kr_config, self.agent_id)

    def _after_tool_call(
        self,
        state: Any,
        tool_name: str,
        tool_input: Dict[str, Any],
        messages: List[Any],
        iteration: int,
        curr_iteration: int,
    ) -> Optional[str]:
        """Knowledge update: a separate, tool-free call whose request and reply
        both stay in the message stream. Returns the stop type, if any."""
        if tool_name == "done":
            return None
        ku_prompt = {
            "role": "user",
            "content": knowledge_update_prompt(state.K, state.R),
        }
        messages.append(ku_prompt)
        self.conv_history.add_internal_message(
            message=ku_prompt,
            iteration_num=curr_iteration,
        )

        ku_response = self.llm.invoke(messages)
        ku_assistant_msg = convert_to_openai_messages(ku_response)
        messages.append(ku_assistant_msg)
        self.conv_history.add_internal_message(
            message=ku_assistant_msg,
            iteration_num=curr_iteration,
        )
        return state.update(ku_response.text(), iteration)

    def _run_one_round(self, message: str) -> SubAgentRoundResult:
        logger.info(f"Agent {self.agent_id} starting process")
        logger.info(f"Agent {self.agent_id} objective: {self.objective}")

        messages = (
            self.prompts["subagent"]
            .get_template("start_with_orchestrator_guidance")
            .compile(
                orchestrator_objective=self.objective,
                orchestrator_guidance=message,
                **self.shared_prompt_templates,
            )
        )

        # The scaffold carries a bounded window of the conversation across
        # rounds; K and R are not carried forward.
        if len(self.conv_history.internal_comms) > 0:
            logger.info(
                f"Agent {self.agent_id} continuing from previous conversation state "
                f"with {len(self.conv_history.internal_comms)} messages"
            )
            messages.extend(self.conv_history.last_n_iterations_messages(n=20))

        curr_iteration = 0
        recent_actions: List[str] = []
        recent_observations: List[str] = []
        consecutive_empty_responses = 0
        state = self._new_round_state()

        for iteration in range(self.max_iterations_per_agent):
            curr_iteration += 1
            logger.info(
                f"Agent {self.agent_id} iteration {iteration}/{self.max_iterations_per_agent} "
                f"| {state.summary()}"
            )

            response = cast(
                AIMessage,
                self.llm_w_tools.invoke(
                    messages,
                    num_retries=2,
                    **self._get_llm_params_dict(),
                ),
            )

            if response.tool_calls:
                consecutive_empty_responses = 0
                tool_call = response.tool_calls[0]
                response.tool_calls = [response.tool_calls[0]]
                tool_name = ""

                response_msg = convert_to_openai_messages(response)
                messages.append(response_msg)
                self.conv_history.add_internal_message(
                    message=response_msg,
                    iteration_num=curr_iteration,
                )

                try:
                    tool_name = tool_call["name"]
                    tool_resp = self.env.execute_tool(tool_call)
                except Exception as e:
                    error_msg = {
                        "role": "user",
                        "content": f"ERROR: Tool **{tool_name}** failed with error: {str(e)}. "
                        "Please check the tool call.",
                    }
                    messages.append(error_msg)
                    self.conv_history.add_internal_message(
                        message=error_msg,
                        iteration_num=curr_iteration,
                    )
                    logger.warning(
                        f"Tool **{tool_name}** failed with error: {str(e)}\n"
                        f"{traceback.format_exc()}"
                    )
                else:
                    tool_msg = convert_to_openai_messages(tool_resp)
                    messages.append(tool_msg)
                    self.conv_history.add_internal_message(
                        message=tool_msg,
                        iteration_num=curr_iteration,
                    )

                    # Track the last three actions and observations for loop detection
                    tool_input = tool_call.get("args", {})
                    action_str = f"{tool_name}({', '.join([f'{k}={v}' for k, v in tool_input.items()])})"
                    obs_str = str(tool_resp.content) if tool_resp else ""
                    recent_actions.append(action_str)
                    recent_observations.append(obs_str)
                    if len(recent_actions) > 3:
                        recent_actions.pop(0)
                        recent_observations.pop(0)

                    if len(recent_actions) >= 3:
                        loop_warn = self._loop_warning(
                            recent_actions[-3:], recent_observations[-3:]
                        )
                        if loop_warn:
                            messages.append(loop_warn)
                            self.conv_history.add_internal_message(
                                message=loop_warn,
                                iteration_num=curr_iteration,
                            )
                            if self.kr_config.break_on_loop_warning:
                                break

                    stop = self._after_tool_call(
                        state, tool_name, tool_input, messages, iteration, curr_iteration
                    )
                    if stop is not None:
                        break

                    remaining = self.max_iterations_per_agent - iteration - 1
                    if remaining == self.max_iterations_per_agent // 4 and remaining > 0:
                        budget_warn = {
                            "role": "user",
                            "content": (
                                f"BUDGET WARNING: You have only {remaining} iterations remaining. "
                                "If you haven't made code changes yet, do so NOW. "
                                "Focus on implementation and submission, not further exploration."
                            ),
                        }
                        messages.append(budget_warn)
                        self.conv_history.add_internal_message(
                            message=budget_warn,
                            iteration_num=curr_iteration,
                        )

                    if tool_name == "done":
                        logger.info(
                            f"Agent {self.agent_id} decided to finish with 'done' tool"
                        )
                        break
                    elif self.env.env_done():
                        logger.info(
                            f"Environment {self.env_name} is done for agent {self.agent_id}"
                        )
                        break

            else:
                consecutive_empty_responses += 1
                error_msg = {
                    "role": "user",
                    "content": "ERROR: No tool calls found. Please use the tools to solve the task.",
                }
                messages.append(error_msg)
                self.conv_history.add_internal_message(
                    message=error_msg,
                    iteration_num=curr_iteration,
                )
                logger.warning(
                    f"Agent {self.agent_id}: No tool calls found in iteration {iteration}"
                )
                if consecutive_empty_responses >= 3:
                    logger.warning(
                        f"Agent {self.agent_id}: {consecutive_empty_responses} consecutive "
                        "empty responses, stopping early"
                    )
                    break

        # Findings summary
        curr_iteration += 1
        findings_message = (
            self.prompts["subagent"]
            .get_template("summarize_findings", with_base=False)
            .compile()
        )[0]
        messages.append(findings_message)
        self.conv_history.add_internal_message(
            message=findings_message,
            iteration_num=curr_iteration,
        )

        llm_response = self.llm.invoke(messages)

        self.conv_history.add_internal_message(
            message=convert_to_openai_messages(llm_response),
            iteration_num=curr_iteration,
        )
        logger.info(
            f"Agent {self.agent_id} completed round {self.conv_history.current_round} "
            f"(n_iterations={self.conv_history.curr_iteration}). "
            f"Final {state.summary()}. "
            f"Findings:\n{llm_response.text()}"
        )

        return SubAgentRoundResult(
            agent_id=self.agent_id,
            findings=llm_response.text(),
            env_status=self.env.env_status(),
        )

    @staticmethod
    def _loop_warning(
        last_actions: List[str], last_obs: List[str]
    ) -> Optional[Dict[str, str]]:
        if len(set(last_actions)) == 1 and last_actions[0] != "":
            return {
                "role": "user",
                "content": (
                    "WARNING: You have repeated the same action 3 times in a row "
                    "with identical results. This approach is not working. "
                    "Try a DIFFERENT strategy:\n"
                    "- If editing a file fails repeatedly, try reading the full file "
                    "first and rewriting it completely\n"
                    "- If a command produces wrong output, change your approach "
                    "rather than re-running it\n"
                    "- Consider whether you're solving the right problem"
                ),
            }
        if len(set(last_obs)) == 1 and last_obs[0] != "":
            return {
                "role": "user",
                "content": (
                    "WARNING: The last 3 tool calls produced identical output. "
                    "You appear to be stuck in a loop. Change your approach."
                ),
            }
        if all(a != "" for a in last_actions):
            tool_names = [a.split("(")[0] if "(" in a else a for a in last_actions]
            if len(set(tool_names)) == 1:
                all_errors = all(
                    "error" in o.lower() or "No such file" in o or "Exit code:" in o
                    for o in last_obs
                    if o
                )
                if all_errors:
                    return {
                        "role": "user",
                        "content": (
                            "WARNING: You have called the same tool 3 times in a row "
                            "and all returned errors. This approach is failing. Stop "
                            "and try a completely different strategy."
                        ),
                    }
        return None
