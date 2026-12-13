# 冒险岛 N：单图研究范围

## 已核查的游戏事实

角色可使用基础攻击或技能打怪。击败怪物可获得经验，物品掉落有概率。不同职业有各自技能，当前角色具备哪些能力，需要结合角色界面确认。[操作说明][controls]、[技能说明][skills]

## 本项目的知识与决策规则

首版只研究一个职业、一张固定地图和少量已校准能力，覆盖移动、跳跃、基础攻击与等待。任务、装备强化、经济、Boss 和跨地图路线不在本版范围。

静态手册说明规则，不证明当前状态：角色位置、朝向、血蓝、怪物是否仍在、技能是否就绪，都以当前决策帧及其已有观测为准。看不清就保留未知，不能把未知填写为满血、无怪或零冷却。输入事件、攻击动画、命中、击杀和掉落是不同证据，不能相互替代。

Manager 在授权范围内负责选定目标、调整策略和判断完成。Worker 根据当前画面选择计划内动作，回报影响执行的证据。死亡、未知弹窗或场景不符时停止输入。本包用于离线画面研究；文字不会自动生成检测器或输入权限。

## 来源索引

核查日期：2026-12-12（Asia/Shanghai）。官方事实与上述项目规则分别维护；实际职业、地图、键位和技能数值仍待校准。

- [Controls and Key Settings][controls]
- [User Interface][ui]
- [Skill Basics][skills]

[controls]: https://docs.maplestoryn.io/msn-101/beginners-guide/get-started/controls-and-key-settings
[ui]: https://docs.maplestoryn.io/msn-101/beginners-guide/get-started/user-interface
[skills]: https://docs.maplestoryn.io/msn-101/beginners-guide/character-progression/skill-basics
