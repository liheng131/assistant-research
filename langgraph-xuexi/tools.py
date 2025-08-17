import os
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from langchain.utilities import SerpAPIWrapper
import os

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

@tool
def rag_retriever_tool(query: str) -> str:
    """当需要从内部知识库（如公司政策文档）中检索信息时，使用此工具。"""
    # ... ChromaDB 检索逻辑...
    print(f"---TOOL: EXECUTING RAG RETRIEVAL FOR QUERY: {query}---")
    # retriever = get_chroma_retriever()
    # results = retriever.invoke(query)
    # return "\n".join(doc.page_content for doc in results)
    return "RAG retrieval results for: " + query
