# 定义 accept_delivery 函数：封装当前模块的一个处理步骤。
def accept_delivery(verdict, enabled, cell, goal):
    # 把 verdict and (not enabled or cell == goal) 作为当前函数的结果返回。
    return verdict and (not enabled or cell == goal)
