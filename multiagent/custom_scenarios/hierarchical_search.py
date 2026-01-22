import numpy as np
from multiagent.core import World, Agent, Landmark
from multiagent.scenario import BaseScenario

class Scenario(BaseScenario):
    def make_world(self, args):
        world = World()
        world.world_length = args.episode_length
        world.current_time_step = 0
        # 开启 3D 模式 (x, y, z)
        world.dim_p = 3
        #设置通信维度为 3 (用于 C-UAV 的卸载决策: 本地/邻居/云)
        world.dim_c = 3
        # 确保协作模式开启 (共用奖励或协作图)
        world.collaborative = True
        
        # --- 1. 配置异构智能体数量 ---
        # 假设 args 中传入了 num_agents，这里我们需要强制按比例分配，或者你可以修改 args 解析
        # 这里为了演示，硬编码 N_C=4, N_S=12 (总数16)
        num_c_uav = 4
        num_s_uav = 12
        world.agents = [Agent() for i in range(num_c_uav + num_s_uav)]
        
        # --- 2. 初始化 C-UAV (索引 0 ~ 3) ---
        for i, agent in enumerate(world.agents[:num_c_uav]):
            agent.name = f'c_uav_{i}'
            agent.type = 'c-uav'
            agent.collide = False # 高空不考虑碰撞，简化物理
            agent.movable = True
            agent.size = 0.2
            # 属性设置
            agent.computing_cap = 10.0 # 高算力
            agent.fov_radius = 2.0     # 大视野 (覆盖大半个地图)
            agent.detect_prob = 0.8
            agent.false_alarm_rate = 0.05
            agent.state.p_pos = np.zeros(world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
            
        # --- 3. 初始化 S-UAV (索引 4 ~ 15) ---
        for i, agent in enumerate(world.agents[num_c_uav:]):
            agent.name = f's_uav_{i}'
            agent.type = 's-uav'
            agent.collide = True
            agent.movable = True
            agent.size = 0.05
            # 属性设置
            agent.computing_cap = 2.0  # 低算力
            agent.fov_radius = 0.3     # 小视野
            agent.detect_prob = 1.0    # 抵近后 100% 确认
            agent.state.p_pos = np.zeros(world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)

        # --- 4. 生成泊松分布目标 (不可见) ---
        self._gen_poisson_targets(world)
        
        # 初始化世界状态
        self.reset_world(world)
        return world

    def _gen_poisson_targets(self, world):
        """生成服从泊松分布的地面目标"""
        # 区域 5km*5km (25e6 m^2), lambda=5e-6 -> exp=125
        # 映射到 MPE 坐标系 [-1, 1] (2x2=4 area unit). 
        # 我们直接用数量模拟，不严格换算单位面积，保证大约 125 个目标
        num_targets = np.random.poisson(125)
        world.hidden_targets = []
        for i in range(num_targets):
            loc = np.random.uniform(-1, 1, 3)
            loc[2] = 0.0 # 地面目标高度为 0
            # 使用 Landmark 结构存储，但 logic 上设为不可见
            target = {'pos': loc, 'id': i, 'discovered': False}
            world.hidden_targets.append(target)

    def reset_world(self, world):
        # 重置全局列表
        world.suspected_targets = [] # 清空疑似点
        world.tasks = []
        
        # 重置 C-UAV (固定高空 300m -> 映射为 0.8)
        c_uavs = [a for a in world.agents if a.type == 'c-uav']
        for agent in c_uavs:
            agent.state.p_pos = np.random.uniform(-1, 1, world.dim_p)
            agent.state.p_pos[2] = 0.8 # 固定高度
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
            agent.energy = agent.max_energy

        # 重置 S-UAV (低空 50-100m -> 映射为 0.1-0.2)
        s_uavs = [a for a in world.agents if a.type == 's-uav']
        for agent in s_uavs:
            agent.state.p_pos = np.random.uniform(-1, 1, world.dim_p)
            agent.state.p_pos[2] = np.random.uniform(0.1, 0.2)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
            agent.energy = agent.max_energy
            
        # 重新生成目标分布 (如果希望每个 episode 目标变动)
        self._gen_poisson_targets(world)

    def reward(self, agent, world):
        # --- 这里的逻辑：利用 reward 函数的调用周期来更新环境逻辑 ---
        # 这是一个 Trick，因为 step() 在 core.py 里，不方便改业务逻辑
        # 我们规定：只有第一个 C-UAV 被调用 reward 时，执行一次全局逻辑更新
        if agent.name == 'c_uav_0':
            self._update_task_logic(world)

        # --- 计算奖励 ---
        rew = 0
        
        # 1. 能量消耗惩罚 (所有无人机都有)
        # 假设速度越大，能耗越大
        speed = np.linalg.norm(agent.state.p_vel)
        rew -= 0.1 * speed 
        
        if agent.type == 'c-uav':
            # R_search: 发现新疑似点奖励
            # (在 _update_task_logic 中计算并累加到 agent.reward_store，这里简化直接返回0，由逻辑控制)
            pass 
            
        if agent.type == 's-uav':
            # R_verify & R_compute
            # 引导 S-UAV 飞向最近的疑似点
            if len(world.suspected_targets) > 0:
                dists = [np.linalg.norm(agent.state.p_pos - t['pos']) for t in world.suspected_targets]
                min_dist = min(dists)
                rew -= 0.5 * min_dist # 距离引导奖励
        
        # 碰撞惩罚
        if agent.collide:
            for a in world.agents:
                if a is agent: continue
                if self.is_collision(a, agent):
                    rew -= 5.0
                    
        return rew

    def _update_task_logic(self, world):
        """核心业务闭环：感知 -> 任务 -> 卸载"""
        
        # A. C-UAV 扫描阶段
        for agent in world.agents:
            if agent.type == 'c-uav':
                # 遍历真实目标
                for target in world.hidden_targets:
                    if target['discovered']: continue
                    dist = np.linalg.norm(agent.state.p_pos - target['pos'])
                    # 在视野内 (C-UAV视野是圆锥，这里简化为球体/距离)
                    if dist < agent.fov_radius:
                        if np.random.random() < agent.detect_prob:
                            # 发现！添加到疑似列表
                            world.suspected_targets.append({'pos': target['pos'], 'is_real': True})
                            target['discovered'] = True
                            # 给该 C-UAV 奖励 (R_search)
                            # agent.reward += 1 (需自行实现 reward 累加机制)
                            
                # 产生虚警 (False Alarm)
                if np.random.random() < agent.false_alarm_rate:
                    # 随机产生一个假目标位置
                    fake_pos = np.random.uniform(-1, 1, 3)
                    fake_pos[2] = 0
                    world.suspected_targets.append({'pos': fake_pos, 'is_real': False})

        # B. S-UAV 验证阶段
        for agent in world.agents:
            if agent.type == 's-uav':
                # 检查是否抵达某个疑似点
                for i, suspect in enumerate(world.suspected_targets):
                    dist = np.linalg.norm(agent.state.p_pos - suspect['pos'])
                    # 必须低空且距离近
                    if dist < agent.fov_radius and agent.state.p_pos[2] < 0.2:
                        # 触发验证
                        if suspect['is_real']:
                            # R_verify: 验证成功 (+100)
                            # 产生计算任务 -> 立即卸载逻辑
                            self._handle_offloading(agent, world)
                        else:
                            # R_verify: 验证失败/假目标 (-5)
                            pass
                        
                        # 移除该疑似点 (已被验证)
                        world.suspected_targets.pop(i)
                        break

    def _handle_offloading(self, s_uav, world):
        """处理计算卸载逻辑"""
        # 找到最近的 C-UAV (母舰)
        c_uavs = [a for a in world.agents if a.type == 'c-uav']
        dists = [np.linalg.norm(s_uav.state.p_pos - c.state.p_pos) for c in c_uavs]
        nearest_c_uav = c_uavs[np.argmin(dists)]
        
        # 获取 C-UAV 的卸载动作 (假设 action.c的前3维代表 Softmax 权重: 本地, 邻居, 云)
        # 注意：这里需要确保 algorithm 输出 dim_c >= 3
        # decision = nearest_c_uav.state.c 
        # 计算时延 T_delay 并转化为负奖励给 s_uav 和 c_uav
        pass

    def observation(self, agent, world):
        # 适配 Graph-MATD3 的观测
        # S-UAV: 自身状态 + 最近 K 个疑似点的相对位置 (作为 Graph Node Feature)
        # C-UAV: 自身状态 + 视野覆盖图/邻居状态
        
        # 基础状态 [vel, pos]
        entity_obs = np.concatenate([agent.state.p_vel, agent.state.p_pos])
        
        if agent.type == 's-uav':
            # 找到最近的 5 个疑似点
            suspect_rel_pos = []
            if len(world.suspected_targets) > 0:
                # 排序逻辑...
                pass
            # 补齐维度...
            pass
            
        return entity_obs # 这里需要根据你的算法输入维度要求进行拼接

    def done(self, agent, world):
        return False

    def is_collision(self, agent1, agent2):
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.linalg.norm(delta_pos)
        dist_min = agent1.size + agent2.size
        return True if dist < dist_min else False