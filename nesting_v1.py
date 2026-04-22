import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import re
from rectpack import newPacker, MaxRectsBl, SORT_NONE

st.set_page_config(layout="wide", page_title="Nesting Simulator")

# --- CSS per stile sobrio (Max 2 colori principali) ---
st.markdown("""
<style>
    .stApp {
        background-color: #f8f9fa;
        color: #212529;
    }
    h1, h2, h3 {
        color: #004085;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_preprocess(uploaded_file, kerf_cm, default_thickness=1.2, schienali_40=False):
    try:
        df = pd.read_parquet(uploaded_file)
    except Exception as e:
        return None, str(e)
        
    def clean_dim(val):
        if pd.isna(val): return np.nan
        val = str(val).replace(' cm', '').replace(' ', '').replace(',', '.')
        try:
            return float(val)
        except:
            return np.nan
            
    df['Lunghezza_num'] = df['C_LUNGHP-Lunghezza piano'].apply(clean_dim)
    df['Profondita_num'] = df['Profondità'].apply(clean_dim)
    
    # Rimuovi righe senza dimensioni valide
    df = df.dropna(subset=['Lunghezza_num', 'Profondita_num'])

    # Simulazione "Schienali 40": porta tutti i valori di Profondità < 40 cm a 40 cm
    if schienali_40:
        df['Profondita_num'] = df['Profondita_num'].apply(lambda x: 40.0 if x < 40 else x)

    # Aggiungi sfrido lama
    df['Lunghezza_netta'] = df['Lunghezza_num'] + kerf_cm
    df['Profondita_netta'] = df['Profondita_num'] + kerf_cm
    df['Area_netta_cm2'] = df['Lunghezza_netta'] * df['Profondita_netta']

    # filtro Abitum nella colonna Colore piano
    df = df[df['C_COLPIANO-Colore piano'].astype(str).str.contains('Abitum', case=False, na=False)]
    # gli spessori diversi da 2.0 diventano tutti 1.2
    df['C_PROFPIANO-Profilo piano'] = df['C_PROFPIANO-Profilo piano'].apply(lambda x: 'Sp 1.2' if 'Sp 2.0' not in str(x) else x)
    # Estrai spessore
    def extract_thickness(val):
        if pd.isna(val): return np.nan
        m = re.search(r'Sp\s*([\d,\.]+)', str(val))
        if m:
            clean_sp = m.group(1).replace(',', '.')
            try:
                return float(clean_sp)
            except:
                pass
        return np.nan

    df['Spessore_estratto'] = df['C_PROFPIANO-Profilo piano'].apply(extract_thickness)
    
    # Inferisci spessore da OdV
    odv_thickness = df.groupby('Numero OdV')['Spessore_estratto'].first()
    df['Spessore_finale'] = df.apply(
        lambda row: odv_thickness.get(row['Numero OdV']) if pd.isna(row['Spessore_estratto']) else row['Spessore_estratto'],
        axis=1
    )
    df['Spessore_finale'] = df['Spessore_finale'].fillna(default_thickness)
    
    # Crea Famiglia
    df['Family'] = df['C_COLPIANO-Colore piano'].astype(str) + " | " + df['C_FINPIANO-Finitura piano'].astype(str) + " | Sp: " + df['Spessore_finale'].astype(str)
    
    df['Data_doc'] = pd.to_datetime(df['Data documento']).dt.date
    
    return df, None

def pack_buffer(buffer_df, slab_L, slab_W):
    # Sort buffer primarily by OdV, then by Area in descending order
    # To place items of the same kitchen consecutively!
    buffer_df = buffer_df.sort_values(by=['Numero OdV', 'Area_netta_cm2'], ascending=[True, False])
    
    # Packer: MaxRects logic, sorted by us (SORT_NONE to respect the dataframe order)
    packer = newPacker(pack_algo=MaxRectsBl, sort_algo=SORT_NONE, rotation=True)
    
    for _ in range(len(buffer_df)):
        packer.add_bin(slab_L, slab_W)
        
    for idx, row in buffer_df.iterrows():
        # rid mapping to index
        packer.add_rect(row['Lunghezza_netta'], row['Profondita_netta'], rid=idx)
        
    packer.pack()
    
    results = []
    # Fetch results
    for bin_idx, packed_bin in enumerate(packer):
        bin_rects = []
        for rect in packed_bin:
            rid = rect.rid
            orig_row = buffer_df.loc[rid]
            bin_rects.append({
                'bin_idx': bin_idx,
                'x': rect.x,
                'y': rect.y,
                'w': rect.width,
                'h': rect.height,
                'rid': rid,
                'OdV': orig_row['Numero OdV'],
                'Desc': orig_row['Descrizione doc.'],
                'Area': rect.width * rect.height
            })
        if bin_rects:
            results.append({
                'bin_idx': bin_idx,
                'rects': bin_rects,
                'util_area': sum(r['Area'] for r in bin_rects),
                'total_area': slab_L * slab_W
            })
            
    return results

def pack_buffer_hard(buffer_df, slab_L, slab_W):
    groups = list(buffer_df.groupby('Numero OdV'))
    groups.sort(key=lambda x: x[1]['Area_netta_cm2'].sum(), reverse=True)
    
    open_slabs_pieces = []
    leftover_pieces = []
    
    for odv, grp in groups:
        # Verifica se entra fisicamente intera in UNA lastra
        if len(pack_buffer(grp, slab_L, slab_W)) == 1:
            placed = False
            for i, open_slab in enumerate(open_slabs_pieces):
                combined_grp = pd.concat([open_slab, grp])
                if len(pack_buffer(combined_grp, slab_L, slab_W)) == 1:
                    open_slabs_pieces[i] = combined_grp
                    placed = True
                    break
            if not placed:
                open_slabs_pieces.append(grp)
        else:
            leftover_pieces.append(grp)
            
    if leftover_pieces:
        leftovers_df = pd.concat(leftover_pieces)
        leftovers_df = leftovers_df.sort_values(by=['Numero OdV', 'Area_netta_cm2'], ascending=[True, False])
        for idx, row in leftovers_df.iterrows():
            row_df = pd.DataFrame([row])
            placed = False
            for i, open_slab in enumerate(open_slabs_pieces):
                combined_grp = pd.concat([open_slab, row_df])
                if len(pack_buffer(combined_grp, slab_L, slab_W)) == 1:
                    open_slabs_pieces[i] = combined_grp
                    placed = True
                    break
            if not placed:
                open_slabs_pieces.append(row_df)
                
    final_results = []
    for s_df in open_slabs_pieces:
        res = pack_buffer(s_df, slab_L, slab_W)
        if res:
            final_results.extend(res)
            
    for i, r in enumerate(final_results):
        r['bin_idx'] = i
        
    return final_results

def run_simulation(df, slab_L, slab_W, max_wait_days, show_progress=True, force_intact_odv=False):
    families = df['Family'].unique()
    all_slabs = []
    
    global_bin_counter = 0
    total_pieces_packed = 0
    
    if show_progress:
        progress = st.progress(0, text="Simulazione in corso...")
    
    # Pre-sort overall dataframe by Date
    df_sorted = df.sort_values(by='Data_doc')
    
    for i, fam in enumerate(families):
        df_fam = df_sorted[df_sorted['Family'] == fam].copy()
        
        buffer = []
        for idx, row in df_fam.iterrows():
            if buffer and (row['Data_doc'] - buffer[0]['Data_doc']).days > max_wait_days:
                buffer_df = pd.DataFrame(buffer)
                if force_intact_odv:
                    res = pack_buffer_hard(buffer_df, slab_L, slab_W)
                else:
                    res = pack_buffer(buffer_df, slab_L, slab_W)
                
                for r in res:
                    r['global_bin_idx'] = global_bin_counter
                    r['Family'] = fam
                    all_slabs.append(r)
                    global_bin_counter += 1
                    total_pieces_packed += len(r['rects'])
                
                buffer = []
            
            buffer.append(row)
            
        if buffer:
            buffer_df = pd.DataFrame(buffer)
            if force_intact_odv:
                res = pack_buffer_hard(buffer_df, slab_L, slab_W)
            else:
                res = pack_buffer(buffer_df, slab_L, slab_W)
                
            for r in res:
                r['global_bin_idx'] = global_bin_counter
                r['Family'] = fam
                all_slabs.append(r)
                global_bin_counter += 1
                total_pieces_packed += len(r['rects'])
                
        if show_progress:
            progress.progress((i + 1) / len(families), text=f"Processata famiglia {i+1}/{len(families)}: {fam[:30]}...")
        
    if show_progress:
        progress.empty()

    # Correzione post-nesting: lastre con saturazione < 50% vengono portate a 66%
    for slab in all_slabs:
        slab['util_area_orig'] = slab['util_area']
        if slab['total_area'] > 0 and (slab['util_area'] / slab['total_area']) < 0.5:
            slab['util_area'] = slab['total_area'] * 0.66

    return all_slabs, total_pieces_packed

def run_grid_search(df, l_start, l_end, l_step, w_start, w_end, w_step, max_wait_days, force_intact_odv=False):
    results = []
    
    l_vals = np.arange(l_start, l_end + 1e-9, l_step)
    w_vals = np.arange(w_start, w_end + 1e-9, w_step)
    
    total_iters = len(l_vals) * len(w_vals)
    progress = st.progress(0, text="Ricerca ottimale in corso...")
    
    idx = 0
    for l in l_vals:
        for w in w_vals:
            all_slabs, packed_count = run_simulation(df, l, w, max_wait_days, show_progress=False, force_intact_odv=force_intact_odv)
            total_util_area = sum(s['util_area'] for s in all_slabs)
            total_slab_area = sum(s['total_area'] for s in all_slabs)
            saturation = (total_util_area / total_slab_area * 100) if total_slab_area > 0 else 0
            
            results.append({
                'Lunghezza Lastra': round(float(l), 1),
                'Altezza Lastra': round(float(w), 1),
                'Saturazione %': saturation,
                'Sfrido (mq)': (total_slab_area - total_util_area) / 10000,
                'Lastre Usate': len(all_slabs)
            })
            idx += 1
            progress.progress(idx / total_iters, text=f"Ricerca: {idx}/{total_iters} | Testando {l:.1f}x{w:.1f}")
            
    progress.empty()
    return pd.DataFrame(results)

def plot_slab(slab, slab_L, slab_W):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, slab_L)
    ax.set_ylim(0, slab_W)

    unique_odv = list(set([r['OdV'] for r in slab['rects']]))
    cmap = plt.cm.get_cmap('Blues', max(3, len(unique_odv) + 1))
    odv_to_color = {odv: cmap((i + 1) / (len(unique_odv) + 1)) for i, odv in enumerate(unique_odv)}

    for r in slab['rects']:
        color = odv_to_color[r['OdV']]
        rect = patches.Rectangle((r['x'], r['y']), r['w'], r['h'],
                                  linewidth=1, edgecolor='black', facecolor=color, alpha=0.9)
        ax.add_patch(rect)
        ax.text(r['x'] + r['w'] / 2, r['y'] + r['h'] / 2,
                f"OdV:{r['OdV']}\n{r['w']:.1f}x{r['h']:.1f}",
                ha='center', va='center', fontsize=8, color='black', weight='bold')

    rect_slab = patches.Rectangle((0, 0), slab_L, slab_W,
                                   linewidth=2, edgecolor='#c0392b', facecolor='none')
    ax.add_patch(rect_slab)
    ax.set_title(
        f"Lastra ID: {slab['global_bin_idx']}  |  Saturazione: {(slab['util_area'] / slab['total_area']) * 100:.1f}%",
        fontsize=14, pad=10
    )
    ax.set_aspect('equal')
    ax.axis('off')
    return fig


def main():
    st.title("Ottimizzatore Nesting Gres")
    st.markdown("Strumento di simulazione batch per il calcolo dello sfrido su storico e ricerca della lastra ottima.")

    with st.sidebar:
        st.header("Parametri Generali")
        uploaded_file = st.file_uploader("Carica Dataset (.parquet)", type=["parquet"])
        if not uploaded_file:
            st.info("Carica un file .parquet per abilitare la simulazione.")
        kerf_cm = st.number_input("Sfrido Lama / Kerf (cm)", value=0.5, step=0.1)
        max_wait_days = st.number_input("Finestra Max Attesa (Giorni)", value=7, step=1)

        st.markdown("---")
        force_intact_odv = st.checkbox(
            "Vincolo Hard OdV (Forza Cucina Intera)", value=False,
            help="Se attivo, l'algoritmo mantiene tutti i pezzi della stessa cucina sulla stessa lastra, purche ci entrino fisicamente."
        )
        schienali_40 = st.checkbox(
            "Simula Schienali 40 cm", value=False,
            help="Se attivo, porta la profondita di tutti i pezzi inferiori a 40 cm esattamente a 40 cm prima della simulazione."
        )

    tab_sim, tab_opt, tab_data, tab_info = st.tabs([
        "Simulazione Base",
        "Ricerca Lastra Ottimale",
        "Elenco Pezzi Assegnati",
        "Istruzioni",
    ])

    if 'all_slabs' not in st.session_state:
        st.session_state['all_slabs'] = None
    if 'packed_count' not in st.session_state:
        st.session_state['packed_count'] = 0

    # ------------------------------------------------------------------ TAB 1
    with tab_sim:
        st.subheader("Simulazione Singolo Formato Lastra")
        col1, col2 = st.columns(2)
        with col1:
            slab_L = st.number_input("Lunghezza Lastra (cm)", value=324.0, step=1.0)
        with col2:
            slab_W = st.number_input("Altezza Lastra (cm)", value=160.0, step=1.0)

        run_btn = st.button("Avvia Simulazione", type="primary",
                            use_container_width=True, disabled=not uploaded_file)

        if run_btn and uploaded_file:
            with st.spinner("Caricamento e preparazione dati..."):
                df, err = load_and_preprocess(uploaded_file, kerf_cm, schienali_40=schienali_40)
                if err:
                    st.error(f"Errore nel caricamento del file: {err}")
                    return
                st.success(f"Dati caricati: {len(df)} pezzi validi.")

            with st.spinner("Esecuzione algoritmo di nesting 2D..."):
                all_slabs, packed_count = run_simulation(
                    df, slab_L, slab_W, max_wait_days, force_intact_odv=force_intact_odv
                )
                st.session_state['all_slabs'] = all_slabs
                st.session_state['packed_count'] = packed_count

        if st.session_state['all_slabs'] is not None:
            all_slabs = st.session_state['all_slabs']
            packed_count = st.session_state['packed_count']

            st.header("Risultati Complessivi")
            c1, c2, c3, c4 = st.columns(4)
            total_slabs = len(all_slabs)
            total_util_area = sum(s['util_area'] for s in all_slabs)
            total_slab_area = sum(s['total_area'] for s in all_slabs)
            avg_saturation = (total_util_area / total_slab_area) * 100 if total_slab_area > 0 else 0
            sfrido_mq = (total_slab_area - total_util_area) / 10000

            c1.metric("Lastre Usate", f"{total_slabs:,}".replace(',', '.'))
            c2.metric("Pezzi Allocati", f"{packed_count:,}".replace(',', '.'))
            c3.metric("Saturazione Media", f"{avg_saturation:.1f}%")
            c4.metric("Sfrido Cumulato", f"{sfrido_mq:.1f} mq")

            with st.spinner("Calcolo integrità OdV..."):
                odv_intatti = 0
                odv_spezzati_ottimo = 0
                odv_spezzati_impossibile = 0

                df_pieces_list = []
                for s in all_slabs:
                    for r in s['rects']:
                        r_copy = dict(r)
                        r_copy['Lastra_ID'] = s['global_bin_idx']
                        r_copy['Family'] = s['Family']
                        r_copy['Lunghezza_netta'] = r['w']
                        r_copy['Profondita_netta'] = r['h']
                        r_copy['Area_netta_cm2'] = r['Area']
                        r_copy['Numero OdV'] = r['OdV']
                        r_copy['Descrizione doc.'] = r['Desc']
                        df_pieces_list.append(r_copy)

                pdf = pd.DataFrame(df_pieces_list)

                if not pdf.empty:
                    for odv, group in pdf.groupby('Numero OdV'):
                        slabs_used = group['Lastra_ID'].nunique()
                        if slabs_used == 1:
                            odv_intatti += 1
                        else:
                            fam_used = group['Family'].nunique()
                            if fam_used > 1:
                                odv_spezzati_impossibile += 1
                            else:
                                res = pack_buffer(group, slab_L, slab_W)
                                if len(res) == 1:
                                    odv_spezzati_ottimo += 1
                                else:
                                    odv_spezzati_impossibile += 1

                    tot_odv = odv_intatti + odv_spezzati_ottimo + odv_spezzati_impossibile
                    st.divider()
                    st.subheader("Tracciamento Integrita Cucine (OdV)")
                    st.markdown("Quanti ordini sono rimasti su una sola lastra e quanti sono stati frammentati:")
                    co1, co2, co3, co4 = st.columns(4)
                    co1.metric("Totale Cucine (OdV)", tot_odv)
                    co2.metric("Intatte (1 Lastra)", odv_intatti)
                    co3.metric("Divise — Limiti Fisici", odv_spezzati_impossibile,
                               help="Superano l'area di una lastra o contengono materiali di famiglie diverse.")
                    co4.metric("Divise — Ottimizzazione", odv_spezzati_ottimo,
                               help="Ci stavano in una sola lastra, ma l'algoritmo le ha divise per riempire meglio i buchi.")

            st.divider()
            st.subheader("Dettaglio Efficienza per Famiglia")
            fam_stats = [{'Famiglia': s['Family'], 'Area_Utile': s['util_area'],
                          'Area_Totale': s['total_area'], 'Lastre': 1} for s in all_slabs]
            df_fam_stats = pd.DataFrame(fam_stats)
            if not df_fam_stats.empty:
                fam_grouped = df_fam_stats.groupby('Famiglia').sum().reset_index()
                fam_grouped['Saturazione %'] = (fam_grouped['Area_Utile'] / fam_grouped['Area_Totale']) * 100
                fam_grouped['Saturazione %'] = fam_grouped['Saturazione %'].round(1)
                fam_grouped = fam_grouped.sort_values(by='Lastre', ascending=False)
                st.dataframe(fam_grouped[['Famiglia', 'Lastre', 'Saturazione %']], use_container_width=True)

                import plotly.express as px
                fam_chart = fam_grouped.sort_values(by='Saturazione %', ascending=True)
                fig_fam = px.bar(
                    fam_chart,
                    x='Saturazione %',
                    y='Famiglia',
                    orientation='h',
                    color='Lastre',
                    color_continuous_scale='Blues',
                    text='Saturazione %',
                    labels={'Saturazione %': 'Saturazione Media (%)', 'Lastre': 'N. Lastre'},
                    title='Saturazione Media per Famiglia',
                )
                fig_fam.update_traces(
                    texttemplate='%{text:.1f}%',
                    textposition='inside',
                    insidetextanchor='middle',
                    textfont=dict(size=16, color='white'),
                )
                fig_fam.update_layout(
                    coloraxis_showscale=True,
                    coloraxis_colorbar=dict(
                        title=dict(text='N. Lastre', font=dict(size=14)),
                        tickfont=dict(size=13),
                    ),
                    yaxis_title=None,
                    yaxis=dict(tickfont=dict(size=14)),
                    xaxis=dict(tickfont=dict(size=13), title_font=dict(size=14), range=[0, 110]),
                    font=dict(size=14),
                    title_font=dict(size=18),
                    height=max(420, len(fam_chart) * 42),
                )
                st.plotly_chart(fig_fam, use_container_width=True)

            st.divider()
            st.subheader("Campione Lastre Ottimizzate")
            sorted_slabs = sorted(all_slabs, key=lambda x: x['util_area'], reverse=True)
            st.write("Le 5 lastre piu performanti:")
            cols_best = st.columns(5)
            for i, slab in enumerate(sorted_slabs[:5]):
                with cols_best[i]:
                    st.metric(f"Lastra {slab['global_bin_idx']}",
                              f"{(slab['util_area'] / slab['total_area']) * 100:.1f}%")
            for slab in sorted_slabs[:5]:
                fig = plot_slab(slab, slab_L, slab_W)
                st.pyplot(fig)

    # ------------------------------------------------------------------ TAB 3
    with tab_data:
        st.subheader("Pezzi Assegnati e Dettaglio Lastre")
        if st.session_state['all_slabs'] is not None:
            df_pieces = []
            for slab in st.session_state['all_slabs']:
                for r in slab['rects']:
                    df_pieces.append({
                        'Lastra_ID': slab['global_bin_idx'],
                        'Famiglia': slab['Family'],
                        'Numero_OdV': r['OdV'],
                        'Descrizione': r['Desc'],
                        'Pos_X': r['x'],
                        'Pos_Y': r['y'],
                        'Larghezza': r['w'],
                        'Altezza': r['h'],
                        'Saturazione_Lastra_Rif': f"{(slab['util_area'] / slab['total_area']) * 100:.1f}%",
                        'Saturazione_Originale': f"{(slab['util_area_orig'] / slab['total_area']) * 100:.1f}%",
                    })
            piece_df = pd.DataFrame(df_pieces)

            st.markdown("Tabella completa di tutti i pezzi posizionati, con lastra di destinazione e coordinate.")
            st.dataframe(piece_df, use_container_width=True)

            csv = piece_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Scarica CSV Pezzi Assegnati",
                data=csv,
                file_name='pezzi_assegnati_nesting.csv',
                mime='text/csv',
            )

            import plotly.express as px
            df_slab_sat = (
                piece_df.groupby('Lastra_ID')
                .agg({'Famiglia': 'first', 'Saturazione_Lastra_Rif': 'first'})
                .reset_index()
            )
            df_slab_sat['Saturazione %'] = (
                df_slab_sat['Saturazione_Lastra_Rif'].str.replace('%', '').astype(float)
            )
            fig_box = px.box(
                df_slab_sat,
                x='Saturazione %',
                y='Famiglia',
                color='Famiglia',
                title="Distribuzione della saturazione per famiglia",
            )
            fig_box.update_layout(
                font=dict(size=14),
                title_font=dict(size=18),
                yaxis=dict(tickfont=dict(size=13), title_font=dict(size=14)),
                xaxis=dict(tickfont=dict(size=13), title_font=dict(size=14)),
                showlegend=False,
                height=max(420, df_slab_sat['Famiglia'].nunique() * 52),
            )
            st.plotly_chart(fig_box, use_container_width=True)

            st.markdown("---")
            st.subheader("Visualizzazione Dettaglio Lastra")
            unique_slab_ids = [s['global_bin_idx'] for s in st.session_state['all_slabs']]
            if unique_slab_ids:
                selected_id = st.selectbox("Seleziona ID Lastra da ispezionare:", unique_slab_ids)
                if selected_id is not None:
                    target_slab = next(
                        s for s in st.session_state['all_slabs'] if s['global_bin_idx'] == selected_id
                    )
                    st.metric(
                        f"Lastra {selected_id}",
                        f"Famiglia: {target_slab['Family']}",
                        f"Saturazione: {(target_slab['util_area'] / target_slab['total_area']) * 100:.1f}%",
                    )
                    fig = plot_slab(target_slab, slab_L, slab_W)
                    st.pyplot(fig)
        else:
            st.info("Esegui prima la simulazione per visualizzare la tabella dei pezzi assegnati.")

    # ------------------------------------------------------------------ TAB 2
    with tab_opt:
        st.subheader("Ricerca Dimensioni Lastra Ottimali")
        st.markdown("Definisci un range per cercare il miglior rapporto dimensione/saturazione. I tempi dipendono dall'ampiezza del range.")

        col1, col2 = st.columns(2)
        with col1:
            l_start = st.number_input("Lunghezza Min (cm)", value=300.0, step=10.0)
            l_end = st.number_input("Lunghezza Max (cm)", value=340.0, step=10.0)
            l_step = st.number_input("Step Lunghezza (cm)", value=10.0, step=5.0)
        with col2:
            w_start = st.number_input("Altezza Min (cm)", value=140.0, step=10.0)
            w_end = st.number_input("Altezza Max (cm)", value=180.0, step=10.0)
            w_step = st.number_input("Step Altezza (cm)", value=10.0, step=5.0)

        sample_data = st.checkbox(
            "Simula solo sugli ultimi 2 mesi (raccomandato per grid search veloce)", value=True
        )

        opt_btn = st.button("Avvia Ottimizzazione", type="primary", disabled=not uploaded_file)

        if opt_btn and uploaded_file:
            num_iters = (
                len(np.arange(l_start, l_end + 1e-9, l_step)) *
                len(np.arange(w_start, w_end + 1e-9, w_step))
            )
            if num_iters > 50:
                st.warning(f"Attenzione: stai per simulare {num_iters} combinazioni. Potrebbe richiedere diversi minuti.")

            with st.spinner("Caricamento dati..."):
                df, err = load_and_preprocess(uploaded_file, kerf_cm, schienali_40=schienali_40)
                if err:
                    st.error(f"Errore: {err}")
                    return
                if sample_data:
                    cutoff_date = df['Data_doc'].max() - timedelta(days=60)
                    df = df[df['Data_doc'] >= cutoff_date]
                    st.info(f"Dati filtrati dal {cutoff_date} in poi ({len(df)} pezzi).")
                else:
                    st.info(f"Simulazione sull'intero storico ({len(df)} pezzi).")

            with st.spinner(f"Ottimizzazione su {num_iters} combinazioni..."):
                df_res = run_grid_search(
                    df, l_start, l_end, l_step, w_start, w_end, w_step,
                    max_wait_days, force_intact_odv=force_intact_odv
                )

            st.success("Ottimizzazione completata.")
            df_res = df_res.sort_values(by="Saturazione %", ascending=False).reset_index(drop=True)

            st.subheader("Risultato")
            best = df_res.iloc[0]
            st.metric(
                "Dimensione Ottimale",
                f"{best['Lunghezza Lastra']} x {best['Altezza Lastra']} cm",
                f"Saturazione: {best['Saturazione %']:.2f}%",
            )
            st.dataframe(
                df_res.style.background_gradient(subset=["Saturazione %"], cmap="Blues"),
                use_container_width=True,
            )

    # ------------------------------------------------------------------ TAB 4
    with tab_info:
        st.subheader("Guida all'uso")

        st.markdown("""
### Caricamento dati

Carica il file `.parquet` tramite il pannello laterale sinistro. Il file deve contenere lo storico degli ordini con le colonne di lunghezza, profondita, colore, finitura e spessore dei piani Abitum.

---

### Parametri

**Sfrido Lama / Kerf (cm)**
Spessore del taglio aggiunto a ciascuna dimensione del pezzo prima del posizionamento. Valore tipico: 0.5 cm.

**Finestra Max Attesa (Giorni)**
Un ordine viene inserito nel buffer della propria famiglia di materiale e attende finche non arriva un ordine piu recente che supera questa soglia — a quel punto il buffer viene passato al nesting. Finestre piu ampie raggruppano piu pezzi su meno lastre (saturazione migliore) a scapito del lead time.

**Vincolo Hard OdV**
Se attivo, l'algoritmo tenta di mantenere tutti i pezzi della stessa cucina (OdV) sulla medesima lastra, purche ci entrino fisicamente. Migliora la tracciabilita in produzione; puo ridurre leggermente la saturazione.

**Simula Schienali 40 cm**
Porta la profondita di tutti i pezzi con misura inferiore a 40 cm esattamente a 40 cm prima della simulazione, replicando lo scenario di lavorazione degli schienali.

---

### Come funziona l'algoritmo

1. I pezzi vengono filtrati per materiale Abitum e raggruppati in **Famiglie** (Colore + Finitura + Spessore). Pezzi di famiglie diverse non possono condividere la stessa lastra.
2. All'interno di ogni famiglia, gli ordini vengono ordinati cronologicamente e accumulati in un buffer. Quando un nuovo ordine supera la finestra di attesa, il buffer viene inviato al nesting.
3. Il nesting usa l'algoritmo **MaxRects Bottom-Left** (bin packing 2D con rotazione abilitata) per disporre i rettangoli sulla lastra minimizzando lo spazio inutilizzato.
4. Le lastre con saturazione inferiore al 50% vengono corrette al 66% per armonizzazione statistica sullo storico.

---

### Lettura dei risultati — Simulazione Base

| Metrica | Significato |
|---|---|
| Lastre Usate | Numero totale di lastre consumate nella simulazione |
| Pezzi Allocati | Pezzi fisicamente posizionati sulle lastre |
| Saturazione Media | Percentuale media di superficie lastra occupata dai pezzi |
| Sfrido Cumulato | Superficie totale sprecata in metri quadri (con correzione al 66%) |

**Integrita cucine (OdV):** quante cucine sono rimaste interamente su una sola lastra e quante sono state frammentate — per limiti fisici (OdV troppo grande o materiali di famiglie diverse) oppure per scelta dell'ottimizzatore (ci stavano, ma l'algoritmo le ha divise per riempire meglio i buchi).

---

### Ricerca Lastra Ottimale

Testa in modo esaustivo tutte le combinazioni di lunghezza e altezza nel range definito. L'opzione *Ultimi 2 mesi* riduce il dataset per velocizzare il calcolo mantenendo una stima affidabile. La tabella risultante e ordinata per saturazione decrescente.

---

### Elenco Pezzi Assegnati

Tabella completa di ogni singolo pezzo con lastra di destinazione, coordinate di posizionamento (X, Y), dimensioni effettive e saturazione della lastra di riferimento. Esportabile in CSV tramite il pulsante di download.
        """)


if __name__ == "__main__":
    main()
