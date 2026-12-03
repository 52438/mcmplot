# 离线边界数据说明

本目录的 Natural Earth 数据用于 `scatter_map` / `choropleth_map`，运行时**不联网**。

| 文件 | 内容 | 来源 |
|---|---|---|
| `ne_50m_admin_0_countries.zip` | 1:50m 国家边界 | https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip |
| `ne_50m_admin_1_states_provinces.zip` | 1:50m 省/州边界（含中国 31 个省级单元、美国 51 个州级单元等） | https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_1_states_provinces.zip |

下载日期：2026-12-02。Natural Earth 数据为 **public domain**，可在论文与竞赛图中使用；
署名非强制，但示例图注保留来源以便复核。数据主页：https://www.naturalearthdata.com/

**边界精度与合规**：50m 适合全局/全国尺度示意，不适合精细市县分析；可用
`basemap_path` / `boundaries` 换成自己的高精度 GeoJSON、Shapefile 或 GeoPackage。
涉及中国正式地图公开展示时，应改用自然资源部标准地图并按规定保留审图号；
本数据不替代标准地图服务。
