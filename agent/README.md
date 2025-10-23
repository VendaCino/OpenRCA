你的所有操作在agent目录下完成
class和model和enum都单独放在单独的文件中，不需要在__init__里定义，用类似java的形式规划项目
保持每个文件的行数较小
尽量保留游有用的注释，一些简单的方法不要有注释

1 构造项目文件夹，包含models agents services common（service都是单例）
在model里创建rca_base_model.py，其他model都需要继承它
在model里创建class clue，包含时间time(seconds): float和info:str
在common里创建一个common_utils.py里面添加一个get_project_root() -> str 方法

2 在agents里创建states.py， 创建一个langgraph state，基于pydantic 2
包含以下内容
收集的线索clue
最大感兴趣的时间范围start, end
当下感兴趣的时间范围start, end

3 在services里创建data load service
使用panda
方法1 读取csv到内存，dict[文件名, data]，每个文件都会有timestamp列
方法2 显示当前加载的文件名
方法3 获取指定文件名内容的desc
方法4 获取指定timestamp范围的所有行的pandas对象，给定limit

4 在agents里创建tools.py
def build_xx_tools(service..)这种格式
先按data load service给出几个tools的builder function


5 在agents里创建 graph.py 和 prompt_template.py

prompt_template 放置一个 SYSTEM_PROMPT = r"""""这样的

graph 里用langgraph创建一个创建graph的方法
叫 create_rca_agent() -> StateGraph

其有2个核心结点 Thinking 和 Query
它们两个是两个独立的agent（分别在agents下创建rca_think_agent.py和rca_query_agent.py）
它们文件里分别创建 create_rca_xxx_agent() -> StateGraph 方法，但不用实现
每个文件上面定义各自agent的state，都继承RCAState

在thinking和query分别 call 这两个子agent

结束条件为 think_count > max_think_count(从参数里给) 或者 query_target = 'no_need_to_search'

走到end_check node

6 下面来实现 thinking agent
修改 rca_think_agent.py 
首先确定它的state
class ThinkState(RCAState):
think_note: Optional[str] = Field(default=None, description="本次思考的备注")
next_query_start_time
next_query_end_time
next_query_content
 

加一个messages: Annotated[List[AnyMessage], operator.add] 用于做为传给模型的消息

node为call_model和check_response和end_process

在prompt_template.py加一个DEFAULT_THINK_SYSTEM_PROMPT，让模型输出对当前线索的思考总结
以及下一步要查询的时间范围（时间戳或者，年月日的时间UTC字符串，可能需要common 里写一个解析字符串到时间戳的工具）和查询的关键内容（字符串）
查询以下面这种格式返回
```properties
# next query
start_time=
end_time=
query=
```

call_model里输入messages 和 system_prompt给模型（模型由create函数参数提供）
在 check_response 里
检测```properties 格式是否合适

如果不正确，生成human message，然后回到call model继续查询

在 end_process 里，把查询条件更新到state里
把思考总结存在think_note


7 下面来实现 query agent
修改 rca_query_agent.py 
参考 rca_think_agent.py
query agent做以下事情

根据给定的
start_time=
end_time=
query=
利用工具搜索获得panda的内容，将内容整理成多条的clue
利用code工具生成字符串文本
让LLM生成code以
```python
```
包裹
build_data_load_tools里的工具会作为function给到code执行的上下文

然后以CodeEvaluator其执行并返回文本

clue可以用下面格式来导出
```properties
# next query
time=
info=
```

你来尝试实现它，你来把控node流转和prompt，保持简洁。

8 在 main agent的 create函数里create那两个子agent，并使用它们。
把thinking和query的history message都记录在main state里，用于下次调用时传递
thinking的结果更新在main state里，然后在调用query时传递
query的clue记录在main state里，将最新的clue list传递给thinkin agent做下一步think
（对了，给thinkagent的prompt加一句如果不需要搜索了，写成no_need_to_search）

9 好，现在来试着运行这个agent

写一个run.py构造这个agent，并执行，LLM选用gemini-flash



# 代码规范
保持简洁，尽量抽象复用代码。
可复用的代码放在common里。
统一文件尽量不超过200行

注释和log可以用中文，错误以及给LLM返回的错误必须用英语

统一用 logger = structlog.get_logger(__name__)
info等级表示重要信息
warn表示可能的错误
error表示不可接受的错误
其他尽量达debug，尽量多打debug，
在非debug level可以用一些emoji来提升关键代码的可读性

除非需要重试，不要try except
import里 不要 try except




