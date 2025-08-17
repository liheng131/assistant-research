import operator
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
# 从 tools.py 导入我们定义的工具
from tools import web_search_tool


class AgentState(TypedDict):
    """
    定义代理的状态。这个字典将在图的节点之间传递。
    Attributes:
    task (str): 用户的初始研究任务。
    messages (Annotated, operator.add]): 对话消息列表，新消息会追加到列表中。
    documents (List[str]): 从工具（如网络搜索）检索到的文档内容列表。
    agent_outcome (str): 代理生成的最终报告或结果。
    """
    task: str
    messages: Annotated[List[str], operator.add]
    documents: List[str]
    agent_outcome: str


# --- 2. 定义图的节点函数 ---
def agent_node(state: AgentState):
    """
    代表我们代理的节点。它根据当前状态决定是直接回应还是调用工具。
    Args:
    state (AgentState): 图的当前状态。
    Returns:
    dict: 对状态的更新。
    """
    print("---NODE: AGENT---")
    # 调用 LLM，传入当前的消息历史
    response = model.invoke(state["messages"])
    # AIMessage 会被追加到 state['messages'] 中
    return {"messages": [response]}


def supervisor_router(state: AgentState) -> str:
    """
    这是主管代理的核心逻辑，一个条件路由器。
    它检查代理的最新消息，并决定下一步的走向。
    Args:
    state (AgentState): 图的当前状态。
    Returns:
    str: 下一个节点的名称。
    """
    print("---NODE: SUPERVISOR ROUTER---")
    # 获取最新的 AI 消息
    last_message = state["messages"][-1]
    # 如果 AI 消息包含工具调用，则路由到工具节点
    if last_message.tool_calls:
        print(" - Decision: Route to tool node.")
        return "tool_node"
    else:
        # 如果没有工具调用，则任务完成，路由到终点
        print(" - Decision: Route to end.")
        return "END"


def synthesis_node(state: AgentState):
    """
    综合节点。在所有信息收集完毕后，生成最终报告。
    注意：在这个简化的架构中，我们让主管决定何时结束。
    在更复杂的架构中，这个节点会在主管路由到它之后被调用。
    这里我们暂时只打印信息，实际项目中会进行复杂的综合分析。
    """
    print("---NODE: SYNTHESIS---")
    # 在实际应用中，这里会有一个提示，让 LLM 根据 state['documents'] 和 state['task'] 生成报告
    final_report = "This is the final synthesized report based on the gathered documents."
    return {"agent_outcome": final_report}


load_dotenv()
# --- 1. 初始化模型和工具 ---
# 初始化一个工具列表
tools = [web_search_tool]
# 创建一个 ToolNode。这是一个特殊的 LangGraph 节点，可以自动调用一个或多个工具。
# 当一个节点返回一个带有 tool_calls 的 AIMessage 时，这个 ToolNode 会被调用。
tool_node = ToolNode(tools)
# 初始化我们的大语言模型
model = ChatTongyi()
# 将工具绑定到模型上。这使得模型在生成响应时，能够“知道”这些工具的存在，并在需要时生成调用它们的指令。
model = model.bind_tools(tools)
# --- 3. 构建图 ---
# 实例化 StateGraph，并传入我们的状态定义
workflow = StateGraph(AgentState)
# 添加节点到图中
# 'agent' 节点是我们的主要工作者，负责调用 LLM
workflow.add_node("agent", agent_node)
# 'tool_node' 是执行工具的特殊节点
workflow.add_node("tool_node", tool_node)
# 设置入口点。当图开始执行时，首先会调用 'agent' 节点。
workflow.set_entry_point("agent")
# 添加条件边。这是图的决策核心。
# 从 'agent' 节点出来后，调用 'supervisor_router' 函数来决定去向。
# 'supervisor_router' 的返回值将决定下一个节点是 'tool_node' 还是 'END'。
workflow.add_conditional_edges(
    "agent",
    supervisor_router,
    {
        "tool_node": "tool_node",
        "END": END
    }
)
# 添加一条普通边。
# 在工具执行完毕后 ('tool_node')，流程总是返回到 'agent' 节点，让它评估工具结果并进行下一步规划。
workflow.add_edge("tool_node", "agent")
# 编译图，使其成为一个可执行的应用
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)
thread_id = "some-unique-conversation-id"
config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 5}

# --- 4. 执行图 ---
if __name__ == "__main__":
    # 定义一个研究任务
    task = '''What are the latest advancements in multi-agent systems using 
            LangGraph, and what are its key benefits for production environments?'''
    # 定义初始状态。我们传入任务描述和一条包含用户请求的 HumanMessage。
    initial_state = {
        "task": task,
        "messages": [HumanMessage(content=task)]
    }
    # 使用.stream() 方法来执行图。
    # 这将返回一个事件流，让我们能够看到每个节点的输出。
    print("\n--- EXECUTING GRAPH ---")
    for event in app.stream(initial_state,config):
        for key, value in event.items():
            print(f"Node: {key}")
    print("---")
    # 打印出每个节点更新后的状态内容
    print(value)
    print("\n===================================\n")
    # 获取最终状态
    final_state = app.invoke(initial_state, config)
    # 打印最终的 AI 回答
    print("\n--- FINAL RESPONSE ---")
    print(final_state['messages'][-1].content)
