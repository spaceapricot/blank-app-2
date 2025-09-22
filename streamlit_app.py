import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os # 파일 존재 여부 확인을 위해 추가

# -----------------------------
# Streamlit app: 해수면/해수온 보고서
# - Navigation by '탭' (페이지 단위)
# - 상호작용 그래프(Plotly)와 지도(Scattergeo)를 포함
# - 실제 데이터가 있을 경우 주석에 따라 파일을 불러오면 됩니다.
# -----------------------------

st.set_page_config(page_title="해수온 상승과 바다의 미래", layout="wide")

# 기본 스타일 (간단한 커스텀 CSS)
st.markdown(
    """
    <style>
    .title {font-size:28px; font-weight:700; color:#003366; text-align:center; padding-bottom: 20px;}
    .section {font-size:20px; font-weight:700; color:#003366}
    .muted {color:#555}
    .card {background:linear-gradient(180deg,#f7fbff,#e8f2ff); padding:18px; border-radius:8px}
    </style>
    """,
    unsafe_allow_html=True,
)


# 상단 타이틀
st.markdown("<div class='title'>🌊 해수온 상승과 바다의 미래: 변화와 대응 전략</div>", unsafe_allow_html=True)


# 세션 상태를 사용하여 보고서 표시 여부 관리
if 'show_report' not in st.session_state:
    st.session_state.show_report = False

# '보고서 보기' 버튼을 누르기 전의 초기 화면
if not st.session_state.show_report:
    # 버튼을 가운데 정렬하기 위해 컬럼 사용
    _, col2, _ = st.columns([3, 2, 3])
    with col2:
        if st.button("보고서 보기", use_container_width=True):
            st.session_state.show_report = True
            st.rerun()  # 상태를 변경하고 앱을 즉시 다시 실행
else:
    # '보고서 보기' 버튼을 누른 후의 화면
    # -----------------------------
    # 데이터 준비
    # -----------------------------

    # 실제 데이터 파일 경로
    sst_file = 'global_sst.csv'
    coral_file = 'coral_data.csv'
    fish_pop_file = 'fish_population.csv'
    fish_prod_file = 'fishery_production.csv'

    # --- 1. 전지구 평균 해수온 데이터 로드 ---
    if os.path.exists(sst_file):
        df_sst = pd.read_csv(sst_file)
        df_sst['delta_prev'] = df_sst['sst'].diff().fillna(0)
        YEARS = df_sst['year'].unique()
    else: # 파일이 없으면 샘플 데이터 생성
        YEARS = np.arange(1970, 2025)
        np.random.seed(42)
        baseline = 14.0
        trend_per_year = 0.015
        noise = np.random.normal(0, 0.05, size=len(YEARS))
        acceleration = np.linspace(0, 0.01, len(YEARS))**2
        global_sst = baseline + trend_per_year * (YEARS - YEARS[0]) + noise + acceleration * 10
        df_sst = pd.DataFrame({'year': YEARS, 'sst': global_sst})
        df_sst['delta_prev'] = df_sst['sst'].diff().fillna(0)


    # --- 2. 지도용 '온도 편차' 데이터 생성 함수 (성능 최종 최적화 버전) ---
    @st.cache_data
    def get_sst_anomaly_data(year):
        # 그리드 밀도를 낮춰 계산량 대폭 감소 (2.5 -> 약 72*144 = 10368개 포인트)
        grid_density = 2.5
        lats = np.arange(-90, 90, grid_density)
        lons = np.arange(-180, 180, grid_density)
        lon_grid, lat_grid = np.meshgrid(lons, lats)

        np.random.seed(year)
        
        anomaly_field = np.zeros_like(lon_grid)
        
        # 시뮬레이션 루프 횟수 및 복잡도 감소
        for _ in range(12):
            lon_center, lat_center = np.random.uniform(-180, 180), np.random.uniform(-70, 70)
            strength = np.random.randn() * 2.5
            size_lon, size_lat = np.random.uniform(30, 70), np.random.uniform(15, 25)
            angle = np.random.uniform(0, np.pi)
            
            lon_r = (lon_grid - lon_center) * np.cos(angle) + (lat_grid - lat_center) * np.sin(angle)
            lat_r = -(lon_grid - lon_center) * np.sin(angle) + (lat_grid - lat_center) * np.cos(angle)
            dist_sq = (lon_r**2 / size_lon**2) + (lat_r**2 / size_lat**2)
            anomaly_field += strength * np.exp(-dist_sq * 2) # exp 감쇠를 더 빠르게

        # 지구 온난화 추세 단순화
        warming_anomaly = (max(0, year - 1990) / 35.0) * 1.5
        anomaly_field += warming_anomaly
        
        # 위도 기반 편차 조정
        anomaly_field -= (np.abs(lat_grid) / 90) * 1.0
        anomaly_field += np.cos(np.pi * lat_grid / 180) * 0.5

        points = pd.DataFrame({
            'lon': lon_grid.ravel(),
            'lat': lat_grid.ravel(),
            'anomaly': anomaly_field.ravel()
        })
        return points


    # --- 3. 산호 백화 데이터 로드 ---
    if os.path.exists(coral_file):
        coral_data = pd.read_csv(coral_file)
        coral_sites = coral_data[['name', 'lat', 'lon']].drop_duplicates().reset_index(drop=True)
        coral_status_by_year = {}
        for year in YEARS:
            if year in coral_data['year'].values:
                 temp_df = coral_data[coral_data['year'] == year]
                 status_map = pd.Series(temp_df.status.values, index=temp_df.name).to_dict()
                 coral_status_by_year[year] = [status_map.get(name, 0) for name in coral_sites['name']]
            else:
                 coral_status_by_year[year] = [0] * len(coral_sites)

    else: # 파일이 없으면 샘플 데이터 생성
        coral_sites = pd.DataFrame({
            'name': ['Great Barrier Reef','Maldives','Red Sea','Philippines','Hawaii','Caribbean'] ,
            'lat': [-18.2871, 3.2028, 24.0, 12.8797, 19.8968, 18.2208],
            'lon': [147.6992, 73.2207, 38.0, 121.7740, -155.5828, -66.5901]
        })
        coral_status_by_year = {}
        for y in YEARS:
            status = []
            for i in range(len(coral_sites)):
                if y < 1998: s = 0
                elif y in [1998, 2010, 2016, 2020]: s = np.random.choice([1, 2], p=[0.4, 0.6])
                elif y > 2015: s = np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3])
                else: s = np.random.choice([0, 1], p=[0.8, 0.2])
                status.append(s)
            coral_status_by_year[y] = status

    # --- 4. 토착 어종 개체수 데이터 로드 ---
    if os.path.exists(fish_pop_file):
        fish_pop = pd.read_csv(fish_pop_file)
        species = [col for col in fish_pop.columns if col != 'year']
    else: # 파일이 없으면 샘플 데이터 생성
        species = ['오징어', '고등어']
        fish_pop = pd.DataFrame({'year': YEARS})
        squid_base = 150000
        squid_decline = np.linspace(0, 0.8, len(YEARS))**2
        fish_pop['오징어'] = squid_base * (1 - squid_decline) + np.random.normal(0, 10000, len(YEARS))
        mackerel_base = 120000
        mackerel_trend = np.linspace(0, 0.1, len(YEARS))
        fish_pop['고등어'] = mackerel_base * (1 + mackerel_trend) + np.random.normal(0, 15000, len(YEARS))


    # --- 5. 수산업 생산량 데이터 로드 ---
    if os.path.exists(fish_prod_file):
        fish_prod = pd.read_csv(fish_prod_file)
    else: # 파일이 없으면 샘플 데이터 생성
        fish_prod = pd.DataFrame({'year': YEARS})
        production = 5e6 * (1 - 0.005 * np.maximum(0, YEARS - 1995))
        production += np.random.normal(0, 1e5, len(YEARS))
        fish_prod['production'] = production


    # -----------------------------
    # 탭 네비게이션
    # -----------------------------
    tab_intro, tab_main1, tab_main2, tab_conclusion = st.tabs([
        "서론", "본론 1: 해수온/지도", "본론 2: 생태/수산", "결론 / 참고자료"
    ])

    # -----------------------------
    # 페이지: 서론
    # -----------------------------
    with tab_intro:
        st.markdown("## 서론 : 우리가 이 보고서를 쓰게 된 이유")
        st.markdown(
            """
            21세기 인류가 직면한 가장 큰 도전 중 하나는 기후 위기입니다. 그중 해수온 상승은 생태계, 경제, 사회 전반에 걸쳐 중대한 영향을 미칩니다.
            이 앱은 관련 데이터를 시각화하여 이해를 돕고, 의사결정에 필요한 인사이트를 제공하고자 합니다.
            """
        )

    # -----------------------------
    # 페이지: 본론 1 (해수온 & 지도)
    # -----------------------------
    with tab_main1:
        st.markdown("## 본론 1. 데이터로 보는 해수온 상승과 해양 환경 변화")
        st.markdown("### 1-1. 전지구 평균 해수온 추이")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_sst['year'], y=df_sst['sst'], mode='lines+markers', name='Global SST (°C)',
            marker=dict(size=6, color='#1f77b4'),
            hovertemplate=('연도: %{x}<br>평균 SST: %{y:.2f} °C<br>' +
                           '전년 대비: %{customdata[0]:+.2f} °C<br>'),
            customdata=np.stack([df_sst['delta_prev']], axis=-1),
        ))
        last_year = int(df_sst['year'].iloc[-1])
        last_val = df_sst['sst'].iloc[-1]
        prev_val = df_sst['sst'].iloc[-2]
        delta_last = last_val - prev_val
        fig.add_annotation(x=last_year, y=last_val,
                           text=f"{last_val:.2f}°C (Δ {delta_last:+.2f}°C vs {last_year-1})",
                           showarrow=True, arrowhead=2)
        fig.update_layout(hovermode='x unified', template='plotly_white', height=450,
                          xaxis_title='Year', yaxis_title='Global Average SST (°C)')
        st.plotly_chart(fig, use_container_width=True)
        st.write(f"**최신 연도:** {last_year}, **평균 SST:** {last_val:.2f}°C, **전년대비:** {delta_last:+.2f}°C")

        st.markdown("---")
        
        year_selected = st.slider('지도 연도 선택', int(YEARS.min()), int(YEARS.max()), int(YEARS.max()) -1, key="slider_main1")
        
        # 최적화된 함수 호출
        map_data = get_sst_anomaly_data(year_selected)

        fig_map = go.Figure(go.Scattergeo(
            lon=map_data['lon'],
            lat=map_data['lat'],
            mode='markers',
            marker=dict(
                color=map_data['anomaly'],
                colorscale='RdBu_r',
                cmin=-4,
                cmax=4,
                colorbar=dict(title='SST Anomaly (°C)'),
                # 마커 크기를 키워 지도에 빈틈이 없도록 조정
                size=7,
                opacity=1.0
            ),
            hoverinfo='none'
        ))

        fig_map.update_geos(
            # 배경 지도가 보이도록 설정
            showland=True, landcolor="darkgrey",
            showocean=True, oceancolor="lightgrey",
            showlakes=False,
            showrivers=False,
            projection_type="natural earth"
        )
        
        fig_map.update_layout(
            height=600,
            margin={"r":0,"t":40,"l":0,"b":0},
            title=f"<b>1-1 지도: 연도별 해수온 편차(Anomaly) 분포 ({year_selected})</b><br><span style='font-size:12px;'>과거 30년(1971-2000) 평균 대비</span>"
        )
        st.plotly_chart(fig_map, use_container_width=True)
        st.markdown("""
        지난 수십 년간 전 세계 평균 해수온은 꾸준히 상승해왔다. 특히 한반도 주변 해역은 전 세계 평균보다 빠른 속도로 온도가 오르고 있으며, 최근에는 ‘해양 열파(marine heatwave)’ 현상이 빈번하게 발생하고 있다.
        """)

        st.markdown("---")
        st.markdown("### 1-2. 산호 백화(bleaching) 지도")

        coral_status = coral_status_by_year.get(year_selected, [0]*len(coral_sites))
        current_coral_sites = coral_sites.copy()
        current_coral_sites['status'] = coral_status

        fig_coral = go.Figure()

        statuses = {
            '정상': {'color': '#FF6347', 'status_val': 0},
            '백화 진행': {'color': '#808080', 'status_val': 1},
            '완전 백화': {'color': '#FFFFFF', 'status_val': 2}
        }

        for status_name, props in statuses.items():
            df_subset = current_coral_sites[current_coral_sites['status'] == props['status_val']]
            # 데이터 유무와 상관없이 범례에 항상 표시되도록 수정
            fig_coral.add_trace(go.Scattergeo(
                lon=df_subset['lon'],
                lat=df_subset['lat'],
                name=status_name,
                mode='markers',
                marker=dict(
                    size=15,
                    color=props['color'],
                    line=dict(width=1, color='black')
                ),
                text=df_subset['name'],
                hovertemplate='<b>%{text}</b><br>상태: ' + status_name + '<extra></extra>'
            ))
        
        # 지도 색상 설정 통합 (오류 수정)
        fig_coral.update_geos(
            showland=True, 
            landcolor='#c2d8b2', 
            oceancolor='#ADD8E6'
        )
        fig_coral.update_layout(
            height=500,
            margin=dict(l=0, r=0, t=30, b=0),
            title=f"Coral Bleaching Status ({year_selected})",
            showlegend=True,
            legend=dict(
                title_text='범례',
                x=0.01,
                y=0.99,
                xanchor='left',
                yanchor='top',
                bgcolor='rgba(255, 255, 255, 0.7)',
                bordercolor='rgba(0,0,0,0.5)',
                borderwidth=1
            )
        )
        st.plotly_chart(fig_coral, use_container_width=True)
        st.markdown("""
        해수온 상승은 산호 백화 현상, 해양 산성화, 해류 변화를 불러일으킨다. 특히 열대와 아열대 지역의 산호초는 수온 변화에 민감하여, 단 몇 도의 상승만으로도 대규모 백화 현상이 발생한다.
        """)


    # -----------------------------
    # 페이지: 본론 2 (생태 / 수산)
    # -----------------------------
    with tab_main2:
        st.markdown("## 본론 2. 사라지는 생명: 해수온 상승이 해양 생태계에 미치는 영향")
        st.markdown("### 2-1. 주요 어종 어획량 변화")
        fig_fish = go.Figure()
        for s in species:
            fig_fish.add_trace(go.Scatter(x=fish_pop['year'], y=fish_pop[s], mode='lines', name=s,
                                          hovertemplate='연도: %{x}<br>어획량: %{y:,.0f}톤<extra></extra>'))
        fig_fish.update_layout(template='plotly_white', height=450, xaxis_title='Year', yaxis_title='어획량 (톤)')
        st.plotly_chart(fig_fish, use_container_width=True)
        st.markdown("""
        해수온 상승은 해양 생물 다양성을 위협한다. 토착 어종의 개체수는 감소하고, 일부 종은 더 차가운 수역으로 이동한다. 동시에 플랑크톤과 저서생물의 변화가 먹이사슬에 영향을 주어 해양 생태계의 균형이 흔들린다.
        """)

        st.markdown("---")
        st.markdown("### 2-2. 수산업 총 생산량 변화")
        fig_prod = go.Figure()
        fig_prod.add_trace(go.Scatter(x=fish_prod['year'], y=fish_prod['production'], mode='lines+markers', name='Production',
                                      hovertemplate='연도: %{x}<br>생산량: %{y:,.0f} 톤<extra></extra>'))
        fig_prod.update_layout(template='plotly_white', height=450, xaxis_title='Year', yaxis_title='총 생산량 (톤)')
        st.plotly_chart(fig_prod, use_container_width=True)
        st.markdown("""
        해수온 상승은 결국 인간의 삶에도 직접적인 충격을 준다. 수산업 생산량이 감소하면서 어업 수익이 줄고, 이는 곧 지역사회 경제와 식량 안보 문제로 이어진다. 특히 어업 의존도가 높은 해안 지역 주민들에게는 생존의 문제가 된다.
        """)

    # -----------------------------
    # 페이지: 결론 & 참고자료
    # -----------------------------
    with tab_conclusion:
        st.markdown("## 결론🏝️")
        st.markdown(
            """
            바다의 온도가 높아지고 있다는 사실은 이제 더 이상 과학자들만의 이야기가 아닙니다. 해수온 상승은 단순히 바닷물이 따뜻해지는 현상이 아니라, 해양 환경 변화 → 해양 생물 다양성 위기 → 사회와 경제 전반에 미치는 파급 효과로 이어지는 복잡적인 문제입니다. 바다가 변하면 결국 우리의 삶이 변하고, 그 영향은 미래 세대에게까지 이어집니다.

    따라서 우리는 지금, 여러 차원에서 함께 실천할 필요가 있습니다.

    1. 정책 차원에서 할 수 있는 일

    정부와 국제 사회는 탄소 배출을 줄이고 바다를 보호하는 정책을 더욱 강화해야 합니다. 온실가스를 줄이기 위한 재생에너지 확대, 해양 보호 구역의 확대, 불법 어업 단속 등이 그 예입니다. 특히 바다는 국경을 가리지 않으므로, 주변 국가와의 협력과 국제적 공조가 무엇보다 중요합니다.

    2. 연구 차원에서 필요한 노력

    해양의 변화를 제대로 이해하려면 지속적인 연구와 관측이 필요합니다. 바다의 온도, 산성화, 미세플라스틱 문제를 실시간으로 모니터링하는 시스템을 구축하면 위기를 미리 알 수 있습니다. 또한 산호초 복원, 탄소 흡수 능력이 높은 해양 생태계(블루 카본)에 대한 연구, 기후 변화에 강한 어종 개발 등도 중요합니다. 최근에는 빅데이터와 인공지능을 활용해 해양 변화를 예측하는 시도도 늘어나고 있습니다.

    3. 시민 차원에서 실천할 수 있는 일

    정책이나 연구만큼 중요한 것이 바로 우리의 작은 행동입니다. 일회용 플라스틱 사용을 줄이고, 해양 쓰레기 줄이기 운동이나 해안 정화 활동에 참여하는 것만으로도 큰 변화를 만들 수 있습니다. 또, 해양 보호 캠페인에 참여하고 주변 사람들에게 바다의 중요성을 알리는 것도 의미 있는 일입니다. 특히 아이들과 청소년에게 환경 교육을 통해 “바다는 우리의 삶과 직결된 존재”라는 사실을 알려주는 것이 필요합니다.

    맺음말

    해수온 상승은 단순한 환경 문제가 아니라, 인류 전체의 생존 조건을 위협하는 문제입니다. 정부의 정책, 과학자들의 연구, 그리고 시민들의 일상적인 실천이 서로 맞물릴 때 우리는 비로소 바다와 지구를 지켜낼 수 있습니다.

    작은 변화가 모여 큰 변화를 만들어내듯, 지금 우리가 하는 선택이 미래 세대의 삶을 결정짓게 될 것입니다.
            """
        )
        st.markdown("### 참고자료")
        st.write("- NOAA Coral Reef Watch: https://coralreefwatch.noaa.gov/")
        st.write("- 뉴스튜브: https://www.newstube.kr/news/articleView.html?idxno=3558")
        st.write("- 위클리서울: https://www.weeklyseoul.net/news/articleView.html?idxno=80741")
        st.write("- Greenpeace: https://www.greenpeace.org/korea/update/18714/blog-ce-all-about-sea-level-rise/")
        st.write("- 한국해양수산개발원(KMI): https://www.kmi.re.kr/")
        st.write("- 해양기후예측센터(OCPC): https://www.ocpc.kr/review")
        st.write("- 한국해양학회지: https://www.ksocean.or.kr/")
        st.write("- 국립중앙과학관 웹진: https://www.science.go.kr/webzine/798/column.html")
        st.write("- 국립해양조사원 자료: https://www.khoa.go.kr/")

