# app-water-tank.py - Streamlit App untuk Water Tank Simulation
# File ini SELF-CONTAINED: semua class definisi sudah termasuk

import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math

# =============================================================================
# 1. KONFIGURASI & SETUP
# =============================================================================

@dataclass
class TankConfig:
    """Konfigurasi parameter sistem tangki air"""
    # Parameter geometri tangki
    tank_radius: float = 1.5           # m (jari-jari tangki silinder)
    tank_height: float = 3.0           # m (tinggi maksimum tangki)
    
    # Parameter pipa
    inlet_flow_rate: float = 0.02      # m³/s (flow rate inlet konstan)
    outlet_area: float = 0.01          # m² (luas penampang outlet)
    discharge_coeff: float = 0.7       # koefisien discharge (C_d)
    
    # Parameter fisika
    gravity: float = 9.81              # m/s²
    initial_water_height: float = 0.5  # m (ketinggian air awal)
    
    # Parameter kontrol
    target_fill_level: float = 0.9     # 90% dari tinggi tangki
    min_water_level: float = 0.2       # 20% (level minimum operasional)
    
    # Parameter simulasi
    simulation_time: float = 120.0     # menit
    time_step: float = 1.0             # detik
    
    # Atribut yang dihitung
    tank_cross_section: float = field(init=False, default=None)
    tank_max_volume: float = field(init=False, default=None)
    
    def __post_init__(self):
        """Validasi dan hitung atribut turunan"""
        self.tank_cross_section = np.pi * self.tank_radius**2
        self.tank_max_volume = self.tank_cross_section * self.tank_height
        
        if self.initial_water_height > self.tank_height:
            st.warning("Peringatan: Ketinggian awal melebihi tinggi tangki!")
            self.initial_water_height = self.tank_height * 0.9
    
    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                 if k not in ['tank_cross_section', 'tank_max_volume']}
        return TankConfig(**params)
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update parameter dan hitung ulang atribut turunan"""
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")


# =============================================================================
# 2. MODEL FISIKA
# =============================================================================

class PhysicsModel:
    """Model fisika untuk sistem tangki air"""
    
    def __init__(self, config: TankConfig):
        self.config = config
    
    def calculate_outlet_flow(self, water_height: float) -> float:
        """Hitung flow rate outlet menggunakan Torricelli's Law: Q = C_d × A × √(2gh)"""
        if water_height <= 0.01:  # Minimal threshold
            return 0.0
        
        velocity = np.sqrt(2 * self.config.gravity * water_height)
        flow_rate = (self.config.discharge_coeff * 
                    self.config.outlet_area * 
                    velocity)
        return flow_rate
    
    def calculate_net_flow(self, water_height: float, 
                          inlet_active: bool = True) -> float:
        """Hitung net flow rate (inlet - outlet)"""
        Q_in = self.config.inlet_flow_rate if inlet_active else 0.0
        Q_out = self.calculate_outlet_flow(water_height)
        return Q_in - Q_out


# =============================================================================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# =============================================================================

class DifferentialEquations:
    """Sistem ODE untuk simulasi tangki air"""
    
    def __init__(self, physics_model: PhysicsModel):
        self.physics = physics_model
        self.config = physics_model.config
    
    def system_equations(self, t: float, y: np.ndarray, 
                        inlet_active: bool = True,
                        outlet_active: bool = True) -> np.ndarray:
        """
        Sistem persamaan diferensial:
        y = [water_height]
        Returns: dy/dt = [dh/dt]
        """
        h = y[0]
        
        # Batasi height dalam range valid
        h = np.clip(h, 0.01, self.config.tank_height)
        
        # Hitung flow rates
        Q_in = self.config.inlet_flow_rate if inlet_active else 0.0
        Q_out = (self.physics.calculate_outlet_flow(h) if outlet_active else 0.0)
        
        # dh/dt = (Q_in - Q_out) / Area
        net_flow = Q_in - Q_out
        dh_dt = net_flow / self.config.tank_cross_section
        
        # Stop perubahan jika tangki penuh/kosong
        if h >= self.config.tank_height - 0.01 and net_flow > 0:
            dh_dt = 0.0
        if h <= 0.01 and net_flow < 0:
            dh_dt = 0.0
        
        return np.array([dh_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        """Kondisi awal sistem"""
        return np.array([self.config.initial_water_height])


# =============================================================================
# 4. SIMULATOR UTAMA
# =============================================================================

class WaterTankSimulator:
    """Simulator utama sistem tangki air"""
    
    def __init__(self, config: TankConfig):
        self.config = config
        self.physics = PhysicsModel(config)
        self.equations = DifferentialEquations(self.physics)
        
        # Results storage
        self.time_history = None
        self.height_history = None
        self.volume_history = None
        self.flow_history = None
        self.results = None
    
    def run_simulation(self, inlet_active: bool = True, 
                      outlet_active: bool = True) -> Dict:
        """Jalankan simulasi"""
        # Setup time
        t_span = (0, self.config.simulation_time * 60)  # seconds
        t_eval = np.arange(0, self.config.simulation_time * 60, 
                          self.config.time_step)
        
        # Initial conditions
        y0 = self.equations.get_initial_conditions()
        
        # Solve ODE system
        solution = solve_ivp(
            fun=lambda t, y: self.equations.system_equations(
                t, y, inlet_active, outlet_active),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9
        )
        
        # Store results
        self.time_history = solution.t / 60.0  # minutes
        self.height_history = np.clip(solution.y[0], 0, self.config.tank_height)
        self.volume_history = (self.height_history * 
                              self.config.tank_cross_section)
        
        # Calculate flow history
        self.flow_history = np.array([
            self.physics.calculate_net_flow(h, inlet_active) if outlet_active 
            else (self.config.inlet_flow_rate if inlet_active else 0)
            for h in self.height_history
        ])
        
        # Calculate metrics
        self.results = self._calculate_metrics(inlet_active, outlet_active)
        
        return self.results
    
    def _calculate_metrics(self, inlet_active: bool, outlet_active: bool) -> Dict:
        """Hitung metrik kinerja sistem"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        target_height = self.config.tank_height * self.config.target_fill_level
        min_height = self.config.tank_height * self.config.min_water_level
        
        time_to_target = self._get_time_to_height(target_height)
        time_to_empty = self._get_time_to_height(0.1)
        
        metrics = {
            'initial_height': self.config.initial_water_height,
            'final_height': float(self.height_history[-1]),
            'max_height': float(np.max(self.height_history)),
            'min_height': float(np.min(self.height_history)),
            'avg_height': float(np.mean(self.height_history)),
            'initial_volume': float(self.volume_history[0]),
            'final_volume': float(self.volume_history[-1]),
            'max_volume': float(np.max(self.volume_history)),
            'tank_capacity': float(self.config.tank_max_volume),
            'fill_percentage': float((self.height_history[-1] / self.config.tank_height) * 100),
            'time_to_target_fill': time_to_target,
            'time_to_empty': time_to_empty,
            'simulation_duration': float(self.time_history[-1]),
            'avg_net_flow': float(np.mean(self.flow_history)),
            'max_inflow': self.config.inlet_flow_rate if inlet_active else 0,
            'max_outflow': float(self.physics.calculate_outlet_flow(self.config.tank_height)),
            'overflow_occurred': bool(np.any(self.height_history >= self.config.tank_height - 0.01)),
            'empty_occurred': bool(np.any(self.height_history <= 0.01)),
            'time_above_min_level': float(np.sum(self.height_history >= min_height) / len(self.height_history) * 100)
        }
        
        return metrics
    
    def _get_time_to_height(self, target_height: float) -> Optional[float]:
        """Waktu untuk mencapai ketinggian tertentu"""
        indices = np.where(self.height_history >= target_height)[0]
        if len(indices) > 0:
            return float(self.time_history[indices[0]])
        return None


# =============================================================================
# 5. VISUALISASI DENGAN PLOTLY
# =============================================================================

class PlotlyVisualization:
    """Kelas untuk visualisasi hasil simulasi dengan Plotly"""
    
    @staticmethod
    def plot_height_profile(simulator: WaterTankSimulator):
        """Plot profil ketinggian air"""
        fig = go.Figure()
        
        time = simulator.time_history
        height = simulator.height_history
        config = simulator.config
        
        fig.add_trace(go.Scatter(
            x=time, y=height,
            mode='lines',
            name='Ketinggian Air',
            line=dict(color='blue', width=3),
            hovertemplate='Waktu: %{x:.1f} menit<br>Ketinggian: %{y:.2f} m<extra></extra>'
        ))
        
        fig.add_hline(y=config.tank_height, line_dash="dash", line_color="red", 
                     opacity=0.7, annotation_text=f"Maksimum ({config.tank_height}m)")
        fig.add_hline(y=config.tank_height * config.target_fill_level, 
                     line_dash="dot", line_color="orange", opacity=0.7,
                     annotation_text=f"Target ({config.target_fill_level*100:.0f}%)")
        fig.add_hline(y=config.tank_height * config.min_water_level, 
                     line_dash="dot", line_color="green", opacity=0.7,
                     annotation_text=f"Minimum ({config.min_water_level*100:.0f}%)")
        
        fig.update_layout(
            title=dict(text='Profil Ketinggian Air dalam Tangki', font=dict(size=18)),
            xaxis_title="Waktu (menit)",
            yaxis_title="Ketinggian (m)",
            hovermode="x unified",
            height=400,
            template="plotly_white",
            yaxis_range=[0, config.tank_height * 1.1]
        )
        
        return fig
    
    @staticmethod
    def plot_quality_metrics(simulator: WaterTankSimulator):
        """Plot metrik kualitas dalam subplot"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Volume Air', 'Net Flow Rate', '% Terisi', 'Skematik Tangki'),
            vertical_spacing=0.15, horizontal_spacing=0.1
        )
        
        time = simulator.time_history
        config = simulator.config
        
        # Plot 1: Volume
        fig.add_trace(
            go.Scatter(x=time, y=simulator.volume_history,
                      mode='lines', name='Volume',
                      line=dict(color='purple', width=2.5)),
            row=1, col=1
        )
        fig.add_hline(y=config.tank_max_volume, line_dash="dash", line_color="red",
                     annotation_text="Kapasitas", row=1, col=1)
        
        # Plot 2: Net Flow
        fig.add_trace(
            go.Scatter(x=time, y=simulator.flow_history * 1000,  # Convert to L/s
                      mode='lines', name='Net Flow',
                      line=dict(color='green', width=2)),
            row=1, col=2
        )
        fig.add_hline(y=0, line_dash="solid", line_color="gray", row=1, col=2)
        
        # Plot 3: Fill percentage
        fill_pct = simulator.height_history / config.tank_height * 100
        fig.add_trace(
            go.Scatter(x=time, y=fill_pct,
                      mode='lines', name='% Terisi',
                      line=dict(color='teal', width=2.5)),
            row=2, col=1
        )
        fig.add_hline(y=config.target_fill_level * 100, line_dash="dot", 
                     line_color="orange", row=2, col=1)
        fig.add_hline(y=config.min_water_level * 100, line_dash="dot", 
                     line_color="green", row=2, col=1)
        
        # Plot 4: Simple tank schematic
        PlotlyVisualization._plot_tank_schematic(simulator, fig, row=2, col=2)
        
        fig.update_layout(
            height=700, showlegend=True, hovermode="x unified",
            template="plotly_white"
        )
        
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=2)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=1)
        fig.update_yaxes(title_text="Flow (L/s)", row=1, col=2)
        fig.update_yaxes(title_text="Terisi (%)", row=2, col=1)
        
        return fig
    
    @staticmethod
    def _plot_tank_schematic(simulator: WaterTankSimulator, fig, row, col):
        """Plot skematik tangki sederhana"""
        config = simulator.config
        current_height = simulator.height_history[-1]
        
        # Tank outline
        fig.add_shape(type="rect", x0=0.2, x1=0.8, y0=0, y1=config.tank_height,
                     line=dict(color="black", width=2), fillcolor="transparent",
                     xref="x", yref="y", row=row, col=col)
        
        # Water fill
        fig.add_shape(type="rect", x0=0.25, x1=0.75, y0=0, y1=current_height,
                     line=dict(color="blue", width=1), fillcolor="skyblue",
                     opacity=0.7, xref="x", yref="y", row=row, col=col)
        
        # Labels
        fig.add_annotation(x=0.5, y=config.tank_height + 0.3, text="Tangki",
                          showarrow=False, font=dict(size=12),
                          xref="x", yref="y", row=row, col=col)
        fig.add_annotation(x=0.9, y=current_height/2, text=f"{current_height:.2f}m",
                          showarrow=False, font=dict(size=10),
                          xref="x", yref="y", row=row, col=col)
        
        fig.update_xaxes(range=[0, 1.2], showticklabels=False, row=row, col=col)
        fig.update_yaxes(range=[0, config.tank_height + 0.5], showticklabels=False, row=row, col=col)


# =============================================================================
# 6. ANALISIS SENSITIVITAS
# =============================================================================

class SensitivityAnalysis:
    """Analisis sensitivitas parameter sistem tangki"""
    
    @staticmethod
    def analyze_parameter_sensitivity(base_config: TankConfig,
                                     parameter_name: str,
                                     values: List[float],
                                     inlet_active: bool = True,
                                     outlet_active: bool = True) -> Dict:
        """Analisis sensitivitas untuk satu parameter"""
        results = []
        
        for value in values:
            config = base_config.copy()
            config.update_parameter(parameter_name, value)
            
            simulator = WaterTankSimulator(config)
            metrics = simulator.run_simulation(inlet_active, outlet_active)
            
            results.append({
                'value': value,
                'simulator': simulator,
                'metrics': metrics
            })
        
        return {'parameter': parameter_name, 'results': results}


# =============================================================================
# 7. FUNGSI STREAMLIT UI
# =============================================================================

def create_sidebar():
    """Sidebar untuk input parameter tangki air"""
    st.sidebar.title("⚙️ Parameter Sistem")
    
    st.sidebar.subheader("📐 Geometri Tangki")
    tank_radius = st.sidebar.slider("Radius Tangki (m)", 0.5, 3.0, 1.5, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tangki (m)", 1.0, 5.0, 3.0, 0.2)
    
    st.sidebar.subheader("🚰 Parameter Aliran")
    inlet_flow_L = st.sidebar.slider("Debit Inlet (L/s)", 5.0, 50.0, 20.0, 1.0)
    inlet_flow = inlet_flow_L / 1000  # Convert to m³/s
    outlet_area_cm2 = st.sidebar.slider("Luas Outlet (cm²)", 50, 300, 100, 10)
    outlet_area = outlet_area_cm2 / 10000  # Convert to m²
    c_d = st.sidebar.slider("Koefisien Discharge (C_d)", 0.5, 0.95, 0.7, 0.05)
    
    st.sidebar.subheader("🎯 Parameter Operasi")
    initial_height = st.sidebar.slider("Ketinggian Awal (m)", 0.0, 2.5, 0.5, 0.1)
    target_fill = st.sidebar.slider("Target Fill Level (%)", 70, 95, 90, 5) / 100
    
    st.sidebar.subheader("⚡ Kontrol Simulasi")
    inlet_active = st.sidebar.checkbox("✅ Inlet Aktif", value=True)
    outlet_active = st.sidebar.checkbox("✅ Outlet Aktif", value=True)
    sim_time = st.sidebar.slider("Durasi Simulasi (menit)", 30, 240, 120, 10)
    
    config = TankConfig(
        tank_radius=tank_radius,
        tank_height=tank_height,
        inlet_flow_rate=inlet_flow,
        outlet_area=outlet_area,
        discharge_coeff=c_d,
        gravity=9.81,
        initial_water_height=initial_height,
        target_fill_level=target_fill,
        min_water_level=0.2,
        simulation_time=float(sim_time),
        time_step=1.0
    )
    
    return config, inlet_active, outlet_active


def display_metrics(results):
    """Tampilkan metrik dalam cards"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📏 Ketinggian Akhir", f"{results['final_height']:.2f} m")
        st.metric("📦 Volume Akhir", f"{results['final_volume']:.2f} m³")
    
    with col2:
        st.metric("📊 % Terisi", f"{results['fill_percentage']:.1f}%")
        target_time = results['time_to_target_fill']
        st.metric("⏱️ Waktu ke Target", 
                 f"{target_time:.1f} mnt" if target_time else "N/A")
    
    with col3:
        st.metric("💧 Net Flow Rata-rata", f"{results['avg_net_flow']*1000:.1f} L/s")
        st.metric("🚨 Overflow", "⚠️ Ya" if results['overflow_occurred'] else "✅ Tidak")
    
    with col4:
        st.metric("📈 Waktu > Level Min", f"{results['time_above_min_level']:.1f}%")
        status = "🟢 Stabil" if results['time_above_min_level'] > 80 else "🟡 Perlu Adjust"
        st.metric("🔧 Status", status)


# =============================================================================
# 8. APLIKASI UTAMA
# =============================================================================

def main():
    """Aplikasi utama Streamlit"""
    st.set_page_config(
        page_title="💧 Simulasi Water Tank",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Header
    st.title("💧 Simulasi Sistem Distribusi Air - Tangki Asrama")
    st.markdown("""
    Aplikasi ini mensimulasikan dinamika tangki air silinder menggunakan model fisika kontinu.
    Sesuaikan parameter di sidebar untuk menganalisis kinerja sistem pengisian & pengosongan.
    """)
    
    # Sidebar untuk input parameter
    config, inlet_active, outlet_active = create_sidebar()
    
    # Jalankan simulasi
    with st.spinner("🔄 Menjalankan simulasi..."):
        try:
            simulator = WaterTankSimulator(config)
            results = simulator.run_simulation(inlet_active, outlet_active)
            st.success("✅ Simulasi selesai!")
        except Exception as e:
            st.error(f"❌ Error saat simulasi: {str(e)}")
            st.stop()
    
    # Tampilkan metrik utama
    display_metrics(results)
    
    # Tabs untuk visualisasi
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Profil Ketinggian", 
        "📊 Metrik Sistem", 
        "🔍 Analisis Sensitivitas", 
        "📋 Data"
    ])
    
    with tab1:
        st.subheader("Profil Ketinggian Air vs Waktu")
        fig_height = PlotlyVisualization.plot_height_profile(simulator)
        st.plotly_chart(fig_height, use_container_width=True)
        
        # Info tambahan
        with st.expander("📖 Penjelasan Grafik"):
            st.markdown("""
            - **Garis biru**: Ketinggian air aktual dalam tangki
            - **Garis merah putus-putus**: Batas maksimum tangki
            - **Garis oranye titik-titik**: Target level pengisian (90%)
            - **Garis hijau titik-titik**: Level minimum operasional (20%)
            """)
    
    with tab2:
        st.subheader("Metrik Kinerja Sistem")
        fig_quality = PlotlyVisualization.plot_quality_metrics(simulator)
        st.plotly_chart(fig_quality, use_container_width=True)
        
        # Evaluasi operasional
        st.subheader("📋 Evaluasi Operasional")
        col1, col2 = st.columns(2)
        
        with col1:
            if results['overflow_occurred']:
                st.error("⚠️ **Overflow Terdeteksi!**\n\nPertimbangkan:\n- Kurangi debit inlet\n- Tambah kapasitas tangki\n- Pasang sensor level otomatis")
            elif results['empty_occurred']:
                st.warning("⚠️ **Tangki Hampir Kosong!**\n\nPertimbangkan:\n- Tambah debit inlet\n- Kurangi ukuran outlet\n- Pasang alarm level rendah")
            else:
                st.success("✅ **Sistem Beroperasi Normal**\n\nTidak terjadi overflow atau kondisi kosong kritis.")
        
        with col2:
            if results['time_above_min_level'] >= 90:
                st.success(f"🟢 **Ketersediaan Air: Excellent**\n\nAir tersedia di atas level minimum {results['time_above_min_level']:.1f}% dari waktu simulasi.")
            elif results['time_above_min_level'] >= 70:
                st.warning(f"🟡 **Ketersediaan Air: Cukup**\n\nAir tersedia di atas level minimum {results['time_above_min_level']:.1f}% dari waktu simulasi.")
            else:
                st.error(f"🔴 **Ketersediaan Air: Kurang**\n\nAir hanya tersedia di atas level minimum {results['time_above_min_level']:.1f}% dari waktu simulasi.")
    
    with tab3:
        st.subheader("🔍 Analisis Sensitivitas Debit Inlet")
        st.markdown("Analisis bagaimana perubahan debit inlet mempengaruhi waktu pengisian tangki.")
        
        inlet_values = [0.01, 0.015, 0.02, 0.025, 0.03]  # m³/s
        inlet_labels = [f"{v*1000:.0f} L/s" for v in inlet_values]
        
        if st.button("🚀 Jalankan Analisis Sensitivitas", type="primary"):
            with st.spinner("Menganalisis..."):
                analysis = SensitivityAnalysis.analyze_parameter_sensitivity(
                    config, 'inlet_flow_rate', inlet_values,
                    inlet_active=True, outlet_active=False
                )
                
                # Buat dataframe hasil
                analysis_data = []
                for r in analysis['results']:
                    analysis_data.append({
                        'Debit Inlet (L/s)': r['value'] * 1000,
                        'Waktu ke Target (menit)': r['metrics']['time_to_target_fill'] or 999,
                        'Ketinggian Akhir (m)': r['metrics']['final_height'],
                        '% Terisi': r['metrics']['fill_percentage']
                    })
                
                df_analysis = pd.DataFrame(analysis_data)
                
                # Tampilkan tabel
                st.dataframe(df_analysis.style.format({
                    'Debit Inlet (L/s)': '{:.0f}',
                    'Waktu ke Target (menit)': '{:.1f}',
                    'Ketinggian Akhir (m)': '{:.2f}',
                    '% Terisi': '{:.1f}'
                }), use_container_width=True)
                
                # Plot sensitivitas
                fig_sens = go.Figure()
                fig_sens.add_trace(go.Scatter(
                    x=df_analysis['Debit Inlet (L/s)'],
                    y=df_analysis['Waktu ke Target (menit)'],
                    mode='lines+markers',
                    name='Waktu Pengisian',
                    line=dict(color='red', width=2),
                    marker=dict(size=8),
                    hovertemplate='Debit: %{x:.0f} L/s<br>Waktu: %{y:.1f} menit<extra></extra>'
                ))
                
                fig_sens.update_layout(
                    title="Sensitivitas: Debit Inlet vs Waktu Pengisian",
                    xaxis_title="Debit Inlet (L/s)",
                    yaxis_title="Waktu ke Target Fill (menit)",
                    hovermode="x unified",
                    template="plotly_white",
                    height=400
                )
                st.plotly_chart(fig_sens, use_container_width=True)
                
                # Insight
                st.info("💡 **Insight**: Semakin besar debit inlet, semakin cepat tangki terisi. Namun, perhatikan risiko overflow jika outlet tidak disesuaikan.")
    
    with tab4:
        st.subheader("📋 Data Simulasi")
        
        # Buat dataframe dari hasil
        data = {
            'Waktu (menit)': simulator.time_history,
            'Ketinggian (m)': simulator.height_history,
            'Volume (m³)': simulator.volume_history,
            'Net Flow (L/s)': simulator.flow_history * 1000
        }
        df = pd.DataFrame(data)
        
        # Tampilkan tabel dengan pagination
        st.dataframe(df.style.format({
            'Waktu (menit)': '{:.1f}',
            'Ketinggian (m)': '{:.2f}',
            'Volume (m³)': '{:.2f}',
            'Net Flow (L/s)': '{:.2f}'
        }), use_container_width=True, height=300)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data sebagai CSV",
            data=csv,
            file_name="water_tank_simulation.csv",
            mime="text/csv",
            type="primary"
        )
        
        # Parameter summary
        with st.expander("📋 Ringkasan Parameter Simulasi"):
            param_dict = {
                "📐 Radius Tangki": f"{config.tank_radius} m",
                "📏 Tinggi Tangki": f"{config.tank_height} m",
                "💧 Debit Inlet": f"{config.inlet_flow_rate*1000:.1f} L/s",
                "🚰 Luas Outlet": f"{config.outlet_area*10000:.0f} cm²",
                "🔧 Koef. Discharge": f"{config.discharge_coeff}",
                "🎯 Ketinggian Awal": f"{config.initial_water_height} m",
                "⏱️ Durasi Simulasi": f"{config.simulation_time} menit",
                "🔌 Inlet Aktif": "✅ Ya" if inlet_active else "❌ Tidak",
                "🔌 Outlet Aktif": "✅ Ya" if outlet_active else "❌ Tidak"
            }
            
            for param, value in param_dict.items():
                st.write(f"{param}: **{value}**")
    
    # Footer
    st.markdown("---")
    st.caption("💧 Simulasi Water Tank | MODSIM Praktikum 4 | IT Del")


if __name__ == "__main__":
    main()