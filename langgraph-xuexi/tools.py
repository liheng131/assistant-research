from langchain_core.tools import tool
from langchain.utilities import SerpAPIWrapper
from dotenv import load_dotenv
import os
from typing import List

load_dotenv()
os.environ["SERPAPI_API_KEY"] = "3a4687f00424aeec3ece488309b49ab6e53bf23dd8f8ec6e32b1f289869229cc"
# 初始化 Tavily 搜索工具。
# max_results=5 表示每次搜索最多返回5个结果。
search = SerpAPIWrapper()


@tool
def web_search_tool(query: str) -> str:
    """
    当需要从互联网上搜索最新信息以回答问题时，请使用此工具。
    它会返回一个包含搜索结果的字符串。
    Args:
    query (str): 需要在网上搜索的查询内容。
    Returns:
    str: 搜索结果的摘要字符串。
    """
    print(f"---TOOL: EXECUTING WEB SEARCH FOR QUERY: {query}---")
    # 调用 Tavily 搜索 API
    results = search.run(query)
    # 将结果列表格式化为单个字符串
    return "\n".join(str(r) for r in results)
    # 在这个项目中，我们暂时不实现 RAG 工具，以简化流程并聚焦于多代理协作。
    # 但在一个完整的企业级应用中，这里会包含一个 RAG 检索器工具。
    # 例如：


from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
# from langchain_community.embeddings import TongyiEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


@tool
def rag_retriever_tool(query: str) -> str:
    """当需要从内部知识库（如公司政策文档）中检索信息时，使用此工具。"""
    model_name = "BAAI/bge-base-zh-v1.5"

    # model_kwargs 指定在哪个设备上运行， 'cpu' 或 'cuda'
    # 如果您有NVIDIA显卡并且配置好了CUDA环境，可以使用 'cuda'
    model_kwargs = {'device': 'cpu'}

    # encode_kwargs 指定是否进行归一化，对于 BGE 模型，官方推荐设置为 True
    encode_kwargs = {'normalize_embeddings': True}

    # 初始化 HuggingFaceEmbeddings
    # LangChain 会自动从 Hugging Face 下载并缓存模型
    # 注意：第一次运行此代码时，会有一个下载模型的过程，需要几分钟，请耐心等待。
    # 下载完成后，后续运行会直接加载本地缓存，速度很快。
    print("正在初始化嵌入模型...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    documents = PyPDFLoader(file_path="./综合宠物饲养知识库.pdf").load()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    fractions = text_splitter.split_documents(documents)
    db = Chroma.from_documents(
        documents=fractions,
        embedding=embedding_model
    )
    # ... ChromaDB 检索逻辑...
    print(f"---TOOL: EXECUTING RAG RETRIEVAL FOR QUERY: {query}---")
    retriever = db.as_retriever()
    results = retriever.invoke(query)
    # retriever = get_chroma_retriever()
    # results = retriever.invoke(query)
    return "\n".join(doc.page_content for doc in results)
    # return "RAG retrieval results for: " + query


if __name__ == "__main__":
    print(rag_retriever_tool("小猫不吃饭怎么办"))
