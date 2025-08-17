from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatTongyi
from dotenv import load_dotenv
load_dotenv()
client = Client()
dataset_name = "AI Research Agent - Test Dataset"
# 检查数据集是否已存在
try:
    dataset = client.read_dataset(dataset_name=dataset_name)
except Exception:
    # 如果不存在，则创建它
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Test dataset for the AI Research Assistant Agent."
    )
    # 添加测试用例
    client.create_examples(
        inputs="AI代理可以通过哪些方式感知环境？",
        # 在更复杂的评估中，可以提供 reference_outputs
        outputs='''AI代理（AI Agent）感知环境的方式主要分为主动探测和被动响应两类，具体机制如下：
        
        一、主动探测（轮询）
        周期性扫描
        AI代理通过固定时间间隔主动采集环境数据（如传感器轮询），例如智能摄像头定期检测画面变化。
        定向数据采集
        使用特定传感器（如生物信号采集芯片、脑电采集系统）获取结构化数据，适用于医疗、机器人等领域。
        二、被动响应（事件驱动）
        外部触发
        通过事件监听机制响应环境变化，如语音助手被唤醒词激活（如海信电视的AI键），或智能摄像头识别婴儿啼哭后触发预警。
        实时流处理
        对连续数据流（如视频、音频）进行实时分析，例如烟雾检测或异常行为识别。
        三、混合感知技术
        部分高级代理结合两种方式，例如：
        
        物联网传感器网络：通过多节点协作实现环境动态感知（如温湿度、运动监测）。
        多模态融合：同时处理视觉、语音等多源数据，提升感知精度（如苹果AI整合机械臂与带屏音箱的交互）''',
        dataset_id=dataset.id,
    )


# 定义一个基于 LLM 的评估器，用于判断答案是否与问题相关
def check_relevance(run: Run, example: Example) -> dict:
    """
    使用 LLM 判断代理的回答是否与原始问题相关。
    """
    evaluator_llm = ChatOpenAI(model="gpt-4", temperature=0)
    prompt = f"""
    Is the following response relevant to the user's question?
    Question: {example.inputs['task']}
    Response: {run.outputs['messages'][-1].content}
    Respond with only "Relevant" or "Irrelevant".
    """
    result = evaluator_llm.invoke(prompt).content
    score = 1 if "Relevant" in result else 0
    return {"key": "relevance_score", "score": score}


from main import app  # 假设我们的图应用在 main.py 中
from langchain_core.messages import HumanMessage


# 定义评估的目标函数
def target_function(inputs: dict):
    # inputs 将是数据集中的一行，例如 {"task": "What is RAG?"}
    initial_state = {
        "task": inputs["task"],
        "messages": [HumanMessage(content=inputs["task"])]
    }
    return app.invoke(initial_state, {"recursion_limit": 5})
    # 运行评估


experiment_results = evaluate(
    target_function,
    data=dataset_name,
    evaluators=[check_relevance],
    experiment_prefix="research-agent-v1",
    metadata={
        "version": "1.0",
        "description": "Initial evaluation of the research agent."
    }
)
