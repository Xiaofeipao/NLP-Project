# 导入 json，供后续代码调用。
import json
# 导入 heapq，供后续代码调用。
import heapq
# 导入 pandas as pd，供后续代码调用。
import pandas as pd 
# 导入 sys，供后续代码调用。
import sys

# 定义 is_goal 函数：封装当前模块的一个处理步骤。
def is_goal(grid, pos, actions, nx, ny):
    # 将 acts 设为 ['up', 'down', 'left', 'right']。
    acts = ['up', 'down', 'left', 'right']

    # 按 i in range(len(acts)) 遍历，逐项执行下面的代码。
    for i in range(len(acts)):
        # 按 j in range(len(acts)) 遍历，逐项执行下面的代码。
        for j in range(len(acts)):
            # 将 actions 设为 actions.replace(acts[i]+acts[j], acts[i]+ ' ' + acts[j])。
            actions = actions.replace(acts[i]+acts[j], acts[i]+ ' ' + acts[j])
    # 将 sequence 设为 actions.split(' ')。
    sequence = actions.split(' ')

    # 按 action in sequence 遍历，逐项执行下面的代码。
    for action in sequence:
        # 将 x 设为 pos[0]。
        x = pos[0]
        # 将 y 设为 pos[1]。
        y = pos[1]
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'left'):
            # 将 pos 设为 (x, y-1)。
            pos = (x, y-1)
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'right'):
            # 将 pos 设为 (x, y+1)。
            pos = (x, y+1)
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'down'):
            # 将 pos 设为 (x+1, y)。
            pos = (x+1, y)
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'up'):
            # 将 pos 设为 (x-1, y)。
            pos = (x-1, y)

        # 建立下面缩进代码块所用的分支或定义。
        if(pos[0] < 0 or pos[1] < 0 or pos[0] >= nx or pos[1] >= ny):
            # 把 0 作为当前函数的结果返回。
            return 0
        # 建立下面缩进代码块所用的分支或定义。
        elif(grid[pos[0]][pos[1]] == 1):
            # 把 2 作为当前函数的结果返回。
            return 2
    
    # 建立下面缩进代码块所用的分支或定义。
    if(grid[pos[0]][pos[1]] == 3):
        # 把 1 作为当前函数的结果返回。
        return 1
    # 执行前面条件均不成立时的分支。
    else: 
        # 把 0 作为当前函数的结果返回。
        return 0

# 定义 a_star 函数：封装当前模块的一个处理步骤。
def a_star(grid, start, goal):
    # 将 actions 设为 [(-1, 0), (1, 0), (0, -1), (0, 1)]。
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    # 定义 heuristic 函数：封装当前模块的一个处理步骤。
    def heuristic(position):
        # 把 abs(position[0] - goal[0]) + abs(position[1] - goal[1]) 作为当前函数的结果返回。
        return abs(position[0] - goal[0]) + abs(position[1] - goal[1])

    # 将 visited 设为 set()。
    visited = set()
    # 将 heap 设为 []。
    heap = []
    # 执行或补充当前语句：heapq.heappush(heap, (0, start, []))。
    heapq.heappush(heap, (0, start, []))

    # 在 heap 成立期间重复执行。
    while heap:
        # 执行或补充当前语句：cost, current, path = heapq.heappop(heap)。
        cost, current, path = heapq.heappop(heap)
        # 检查条件 grid[current[0]][current[1]] == 3，成立时进入下面的分支。
        if grid[current[0]][current[1]] == 3:
            # 把 len(path + [current]) 作为当前函数的结果返回。
            return len(path + [current])

        # 检查条件 current in visited，成立时进入下面的分支。
        if current in visited:
            # 跳过本次循环剩余操作，进入下一轮。
            continue

        # 执行或补充当前语句：visited.add(current)。
        visited.add(current)

        # 按 action in actions 遍历，逐项执行下面的代码。
        for action in actions:
            # 将 neighbor 设为 (current[0] + action[0], current[1] + action[1])。
            neighbor = (current[0] + action[0], current[1] + action[1])

            # 检查条件 0 <= neighbor[0] < len(grid) and 0 <= neighbor[1] < len(grid[1])，成立时进入下面的分支。
            if 0 <= neighbor[0] < len(grid) and 0 <= neighbor[1] < len(grid[1]):
                # 检查条件 grid[neighbor[0]][neighbor[1]] != 1，成立时进入下面的分支。
                if grid[neighbor[0]][neighbor[1]] != 1:
                    # 将 new_cost 设为 cost + 1。
                    new_cost = cost + 1
                    # 将 new_path 设为 path + [current]。
                    new_path = path + [current]
                    # 执行或补充当前语句：heapq.heappush(heap, (new_cost + heuristic(neighbor), neighbor, new_path))。
                    heapq.heappush(heap, (new_cost + heuristic(neighbor), neighbor, new_path))

    # 把 100 作为当前函数的结果返回。
    return 100

# 定义 distance_from_goal 函数：封装当前模块的一个处理步骤。
def distance_from_goal(grid, pos, actions, nx, ny):
    # 将 goal 设为 ()。
    goal = ()
    # 按 i in range(len(grid)) 遍历，逐项执行下面的代码。
    for i in range(len(grid)):
        # 按 j in range(len(grid[i])) 遍历，逐项执行下面的代码。
        for j in range(len(grid[i])):
            # 建立下面缩进代码块所用的分支或定义。
            if(grid[i][j] == 3):
                # 将 goal 设为 (i, j)。
                goal = (i, j)

        # 将 sequence 设为 actions.split(' ')。
        sequence = actions.split(' ')

    # 按 action in sequence 遍历，逐项执行下面的代码。
    for action in sequence:
        # 将 x 设为 pos[0]。
        x = pos[0]
        # 将 y 设为 pos[1]。
        y = pos[1]
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'left'):
            # 将 pos 设为 (x, y-1)。
            pos = (x, y-1)
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'right'):
            # 将 pos 设为 (x, y+1)。
            pos = (x, y+1)
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'down'):
            # 将 pos 设为 (x+1, y)。
            pos = (x+1, y)
        # 建立下面缩进代码块所用的分支或定义。
        if(action == 'up'):
            # 将 pos 设为 (x-1, y)。
            pos = (x-1, y)

        # 建立下面缩进代码块所用的分支或定义。
        if(pos[0] < 0 or pos[1] < 0 or pos[0] >= nx or pos[1] >= ny):
            # 把 100 作为当前函数的结果返回。
            return 100
        # 建立下面缩进代码块所用的分支或定义。
        if(grid[pos[0]][pos[1]] == 1):
            # 把 -1 作为当前函数的结果返回。
            return -1
    
    # 把 a_star(grid, (pos[0], pos[1]), (goal[0], goal[1])) 作为当前函数的结果返回。
    return a_star(grid, (pos[0], pos[1]), (goal[0], goal[1]))

# 定义 is_optimal 函数：封装当前模块的一个处理步骤。
def is_optimal(grid, ground_truth, pos, actions, nx, ny):

    # 把 is_goal(grid, pos, actions, nx, ny) == 1 and (len(actions.replace(' ', '')) <= len(ground_truth.replace(' ', ''))) 作为当前函数的结果返回。
    return is_goal(grid, pos, actions, nx, ny) == 1 and (len(actions.replace(' ', '')) <= len(ground_truth.replace(' ', '')))

# 定义 get_metrics 函数：封装当前模块的一个处理步骤。
def get_metrics(data, data_original, nb_obstacles=None):

    # 将 ans 设为 0。
    ans = 0
    # 将 manhattan 设为 0。
    manhattan = 0
    # 将 invalid 设为 0。
    invalid = 0
    # 将 em 设为 0。
    em  = 0
    # 将 opt 设为 0。
    opt = 0
    # 将 off_grid 设为 0。
    off_grid = 0
    # 将 cnt 设为 0。
    cnt = 0
    # 将 path_length 设为 []。
    path_length = []
    # 将 valid 设为 0。
    valid = 0
    # 按 i in range(len(data)) 遍历，逐项执行下面的代码。
    for i in range(len(data)):

        # 将 grid 设为 data_original[i]['world']。
        grid = data_original[i]['world']
        # 将 predicted 设为 data[i]['generated'][0]。
        predicted = data[i]['generated'][0]
        # 将 truth 设为 data[i]['ground_truth']。
        truth = data[i]['ground_truth']
        # 建立下面缩进代码块所用的分支或定义。
        if('Goal not reachable' in truth):
            # 跳过本次循环剩余操作，进入下一轮。
            continue
        # 将 obsts 设为 0。
        obsts = 0
        # 按 k in range(len(grid)) 遍历，逐项执行下面的代码。
        for k in range(len(grid)):
            # 按 p in range(len(grid[0])) 遍历，逐项执行下面的代码。
            for p in range(len(grid[0])):
                # 根据 (grid[k][p] == 1) 更新 obsts。
                obsts += (grid[k][p] == 1)
        
        #print(obsts)

        # 建立下面缩进代码块所用的分支或定义。
        if(nb_obstacles is None or obsts >= nb_obstacles):

                # 根据 (truth.replace(' ', '') == output_data[i]['generated'][0].replace(' ', '')) 更新 em。
                em += (truth.replace(' ', '') == output_data[i]['generated'][0].replace(' ', ''))

                
                # 按 k in range(len(grid)) 遍历，逐项执行下面的代码。
                for k in range(len(grid)):
                    # 按 p in range(len(grid[0])) 遍历，逐项执行下面的代码。
                    for p in range(len(grid[0])):
                        # 输出当前进度或计算结果，便于检查运行过程。
                        print(grid[k][p], end = ' ')
                        # 建立下面缩进代码块所用的分支或定义。
                        if(grid[k][p] == 2):
                            # 将 init 设为 (k, p)。
                            init = (k, p)
                    # 输出当前进度或计算结果，便于检查运行过程。
                    print()
                # 输出当前进度或计算结果，便于检查运行过程。
                print()

                # 根据 1 更新 cnt。
                cnt += 1
                
                # 将 test 设为 is_goal(grid, init, predicted, len(grid), len(grid[0]))。
                test = is_goal(grid, init, predicted, len(grid), len(grid[0]))
                # 建立下面缩进代码块所用的分支或定义。
                if(test == 1): 
                    # 根据 1 更新 ans。
                    ans += 1
                # 建立下面缩进代码块所用的分支或定义。
                elif(test == 2):
                    # 根据 1 更新 off_grid。
                    off_grid += 1

                # 输出当前进度或计算结果，便于检查运行过程。
                print(truth.split(' '))
                # 将 pp 设为 {。
                pp = {
                    # 给当前数据结构或函数调用补充 'n': len(truth.split(' ')[:-1]) 这一项。
                    'n': len(truth.split(' ')[:-1]),
                    # 给当前数据结构或函数调用补充 'exact_match':  (truth.replace(' ', '') == output_data[i]['generated'][0].replace(' ', '')) * 1 这一项。
                    'exact_match':  (truth.replace(' ', '') == output_data[i]['generated'][0].replace(' ', '')) * 1,
                    # 给当前数据结构或函数调用补充 'success': (test == 1) * 1 这一项。
                    'success': (test == 1) * 1,
                    # 给当前数据结构或函数调用补充 'optimal': is_optimal(grid, truth, init, predicted, len(grid), len(grid[0])) * 1 这一项。
                    'optimal': is_optimal(grid, truth, init, predicted, len(grid), len(grid[0])) * 1,
                    # 执行或补充当前语句：'valid': (distance_from_goal(grid, init, predicted, len(grid), len(grid[0])) != -1。
                    'valid': (distance_from_goal(grid, init, predicted, len(grid), len(grid[0])) != -1 
                            # 执行或补充当前语句：and distance_from_goal(grid, init, predicted, len(grid), len(grid[0])) != 100) * 1。
                            and distance_from_goal(grid, init, predicted, len(grid), len(grid[0])) != 100) * 1
                }
                # 将 dist 设为 distance_from_goal(grid, init, predicted, len(grid), len(grid[0]))。
                dist = distance_from_goal(grid, init, predicted, len(grid), len(grid[0]))

                # 根据 is_optimal(grid, truth, init, predicted, len(grid), len(grid[0])) 更新 opt。
                opt += is_optimal(grid, truth, init, predicted, len(grid), len(grid[0]))

                # 建立下面缩进代码块所用的分支或定义。
                if(dist == -1 or dist == 100):
                    # 根据 1 更新 invalid。
                    invalid += 1
                # 建立下面缩进代码块所用的分支或定义。
                elif(dist != -1): 
                    # 根据 dist 更新 manhattan。
                    manhattan += dist
                    # 根据 1 更新 valid。
                    valid += 1

                # 执行或补充当前语句：path_length.append(pp)。
                path_length.append(pp)
        
    # 把 { 作为当前函数的结果返回。
    return {
        # 给当前数据结构或函数调用补充 'Total': cnt 这一项。
        'Total': cnt,
        # 给当前数据结构或函数调用补充 'Exact match': em / cnt 这一项。
        'Exact match': em / cnt,
        # 给当前数据结构或函数调用补充 'Success rate': ans / cnt 这一项。
        'Success rate': ans / cnt,
        # 给当前数据结构或函数调用补充 'Distance': manhattan / valid 这一项。
        'Distance': manhattan / valid,
        # 给当前数据结构或函数调用补充 'Feasible': 1 - invalid / cnt 这一项。
        'Feasible': 1 - invalid / cnt,
        # 执行或补充当前语句：'Optimal': opt / cnt。
        'Optimal': opt / cnt
    }, path_length

# 将 f 设为 open(sys.argv[1])。
f = open(sys.argv[1])
# 将 output_data 设为 json.load(f)。
output_data = json.load(f)

# 将 f2 设为 open(sys.argv[2])。
f2 = open(sys.argv[2])
# 将 data_original 设为 json.load(f2)。
data_original = json.load(f2)

# 输出当前进度或计算结果，便于检查运行过程。
print(len(output_data), len(data_original))

# 执行或补充当前语句：metrics, path_length = get_metrics(output_data, data_original, None)。
metrics, path_length = get_metrics(output_data, data_original, None)

# 按 metric in metrics 遍历，逐项执行下面的代码。
for metric in metrics:
    # 输出当前进度或计算结果，便于检查运行过程。
    print(metric, metrics[metric])
