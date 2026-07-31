import datetime
import logging

import httpx

logger = logging.getLogger("InlandEmpire.Weather")


async def get_weather_and_time(location: str = ""):
    """
    通过 wttr.in 获取真实的实时气象数据。
    支持格式: "Hangzhou", "30.2,120.1", 或空字符串(自动IP定位)
    """
    now = datetime.datetime.now()
    current_time = now.strftime("%H:%M")

    # 默认兜底数据
    weather_data = {
        "location": location or "未知领域",
        "time": current_time,
        "weather": "灰蒙蒙的",
        "temperature": "15°C",
        "description": "城市在呼吸，但你听不清它的频率。",
    }

    try:
        # wttr.in 接口: format=j1 返回详细 JSON
        url = f"https://wttr.in/{location}?format=j1"
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url)
            if response.status_code == 200:
                data = response.json()
                current = data["current_condition"][0]
                area = data["nearest_area"][0]

                # 提取多层级地名
                city_name = area["areaName"][0]["value"]
                region = area["region"][0]["value"]
                # 方案一：粗粒度化逻辑
                # 如果具体区域名（如仓前）与大区域名（如杭州/浙江）不同，尝试寻找更具代表性的地名
                major_cities = [
                    "Hangzhou",
                    "Shanghai",
                    "Beijing",
                    "Shenzhen",
                    "Guangzhou",
                    "Chengdu",
                    "杭州",
                    "上海",
                    "北京",
                    "深圳",
                    "广州",
                    "成都",
                ]

                display_location = ""
                if any(city in region for city in major_cities):
                    display_location = region  # 优先使用城市名（如 Hangzhou）
                elif any(city in city_name for city in major_cities):
                    display_location = city_name
                else:
                    display_location = f"{city_name}, {region}"

                weather_data.update(
                    {
                        "location": display_location,
                        "weather": current["lang_zh"][0]["value"]
                        if "lang_zh" in current
                        else current["weatherDesc"][0]["value"],
                        "temperature": f"{current['temp_C']}°C",
                        "feels_like": f"{current['FeelsLikeC']}°C",
                        "humidity": f"{current['humidity']}%",
                        "description": f"云层覆盖率 {current['cloudcover']}%，风速 {current['windspeedKmph']}km/h",
                    }
                )
                logger.info(
                    f"☁️ 气象引擎响应成功: {weather_data['location']} - {weather_data['weather']}"
                )
    except Exception as e:
        logger.error(f"❌ 气象引擎调用失败: {e}")

    return weather_data
