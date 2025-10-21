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




