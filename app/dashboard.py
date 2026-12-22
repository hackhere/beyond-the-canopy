"""Beyond the Canopy: offline biodiversity review dashboard.

    .venv\\Scripts\\streamlit run app/dashboard.py
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canopy.common import DATA, MODELS, OUTPUTS, FPS, MEL_HZ, SR, cached_logmel, decode, logmel, readcsv

st.set_page_config(page_title='Beyond the Canopy', layout='wide')
COLORS = {'known': '#2e7d32', 'potentially unfamiliar': '#d81b60', 'noise / false detection': '#9e9e9e', 'ambiguous': '#f9a825'}


@st.cache_data
def load(name):
    p = OUTPUTS / name
    return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()


@st.cache_data
def report(name):
    p = MODELS / f'{name}.json'
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def boxes_for(file):
    return [r for r in readcsv(DATA / 'wgh/annotation.csv') if r['Filename'] == file]


def media_path(row):
    src = row['source']
    if src == 'wgh':
        return DATA / 'wgh/media' / row['file']
    if src == 'wgh-unlabelled':
        return DATA / 'wgh-unlabelled/media' / row['file']
    if src.startswith('esc50'):
        return DATA / 'esc50/audio' / row['file']
    return DATA / 'starter/video' / row['file']


def spectrogram(path, t0, t1, windows=None, file=None):
    spec = np.asarray(cached_logmel(path), dtype='float32')
    a, b = int(t0 * FPS), min(spec.shape[1], int(t1 * FPS))
    t = np.arange(a, b) / FPS
    fig = go.Figure(go.Heatmap(z=spec[:, a:b], x=t, y=MEL_HZ, colorscale='Viridis', showscale=False))
    for r in (boxes_for(file) if file else []):
        s, e = float(r['Start Time (s)']), float(r['End Time (s)'])
        if e >= t0 and s <= t1:
            fig.add_shape(type='rect', x0=s, x1=e, y0=float(r['Low Freq (Hz)']), y1=float(r['High Freq (Hz)']),
                          line=dict(color='white', width=1))
            fig.add_annotation(x=s, y=float(r['High Freq (Hz)']), text=r['Species eBird Code'], showarrow=False,
                               font=dict(color='white', size=10), yshift=6)
    if windows is not None:
        for _, w in windows.iterrows():
            if t0 <= w['time'] < t1:
                fig.add_shape(type='rect', x0=w['time'] + .05, x1=w['time'] + .95, y0=7700, y1=8000,
                              fillcolor=COLORS[w['decision']], line_width=0)
    fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), xaxis_title='seconds',
                      yaxis_title='Hz (mel scale)', yaxis_type='log')
    return fig


summary = json.loads((OUTPUTS / 'summary.json').read_text()) if (OUTPUTS / 'summary.json').exists() else {}
audio, images, clusters = load('audio_events.csv'), load('image_events.csv'), load('clusters.csv')
st.title('Beyond the Canopy: biodiversity review')
st.sidebar.caption('Fictional dashboard test cases live on a separate page (`app/fictional_cases.py`) and never appear here.')
st.caption('Every model here was trained in this project from random initialisation. Predictions are kept separate from '
           'ground truth. Bars above spectrograms show model decisions; white boxes are expert annotations.')
if audio.empty:
    st.error('No outputs yet. Run `python -m canopy.analysis.run` after training.')
    st.stop()

tabs = st.tabs(['Overview', 'Audio review', 'Camera & photos', 'Unknown clusters', 'Investigation queue',
                'Multimodal fusion', 'Ecology & trends', 'Analyse a file'])

# ------------------------------------------------------------------ overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric('Audio windows analysed', f'{len(audio):,}')
    c[1].metric('Audio files', audio['file'].nunique())
    c[2].metric('Images analysed', len(images))
    c[3].metric('Unfamiliar candidates', int((audio['decision'] == 'potentially unfamiliar').sum()))
    c[4].metric('Recurring clusters', summary.get('clusters_not_artefact', 0))
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(audio, x='source', color='decision', color_discrete_map=COLORS,
                                   title='Audio decisions by source').update_layout(height=350), width='stretch')
    if not images.empty:
        right.plotly_chart(px.histogram(images, x='collection', color='decision', color_discrete_map=COLORS,
                                        title='Image decisions by collection').update_layout(height=350), width='stretch')
    st.subheader('Model cards (held-out test split)')
    cards = []
    for name in ['audio_cnn', 'image_caltech', 'image_swg', 'image_inaturalist']:
        r = report(name)
        if r:
            t = r['test']
            cards.append(dict(model=name, init=r['initialization'], seconds=r['seconds'],
                              known_f1=t.get('known_macro_f1', t.get('test_macro_f1')), accuracy=t.get('test_accuracy'),
                              unknown_auroc=t.get('unknown_auroc'), unknown_recall_5fpr=t.get('unknown_recall_at_5pct_fpr'),
                              noise_or_empty_rejection=t.get('noise_rejection', t.get('empty_rejection')), warning=r['warning']))
    st.dataframe(pd.DataFrame(cards), width='stretch', hide_index=True)
    r = report('audio_cnn')
    if r:
        st.markdown('**Audio decisions on the test split by ground truth** (rows sum to 1)')
        st.dataframe(pd.DataFrame(r['test']['decision_rates_by_truth']).T, width='stretch')
        st.plotly_chart(px.line(pd.DataFrame({k: pd.Series(v) for k, v in r['curves'].items()}),
                                title='Training loss (SSL then supervised)').update_layout(height=280), width='stretch')
    with st.expander('Data inventory'):
        st.markdown((DATA / 'STATUS.md').read_text(encoding='utf8'))

# ------------------------------------------------------------------ audio
with tabs[1]:
    files = audio.groupby(['source', 'file', 'split']).size().reset_index()[['source', 'file', 'split']]
    choice = st.selectbox('Recording', files.itertuples(index=False), format_func=lambda r: f'{r.file}  [{r.source}, {r.split}]')
    sel = audio[audio['file'] == choice.file].sort_values('time')
    dur = float(sel['time'].max() + 2)
    t0 = st.slider('Start (s)', 0., max(0., dur - 2), 0., 1.)
    span = st.select_slider('Span (s)', [5, 10, 20, 30, 60], 20)
    path = media_path(sel.iloc[0])
    st.plotly_chart(spectrogram(path, t0, t0 + span, sel, choice.file if choice.source == 'wgh' else None), width='stretch')
    st.audio(decode(path, t0, span), sample_rate=SR)
    cols = ['time', 'decision', 'labels', 'truth', 'reason', 'p_noise', 'p_bio', 'novelty', 'snr_db', 'quality_flags',
            'eco_reasons', 'nearest', 'priority']
    st.dataframe(sel[(sel['time'] >= t0) & (sel['time'] < t0 + span)][[c for c in cols if c in sel]], width='stretch', hide_index=True)
    if choice.source == 'wgh' and sel['weather'].notna().any():
        st.caption('Context: ' + str(sel['weather'].dropna().iloc[0]))

# ------------------------------------------------------------------ images
with tabs[2]:
    if images.empty:
        st.info('No image model trained yet.')
    else:
        col = st.selectbox('Collection', sorted(images['collection'].unique()))
        dec = st.multiselect('Decision', list(COLORS), list(COLORS))
        split = st.multiselect('Split', sorted(images['split'].unique()), ['test', 'val'] if 'test' in set(images['split']) else None)
        view = images[(images['collection'] == col) & images['decision'].isin(dec) & images['split'].isin(split or images['split'].unique())]
        st.caption(f'{len(view)} images. Truth labels come from the source annotations and are not model inputs. '
                   'Yellow = annotated boxes; cyan = boxes found by the from-scratch detector, each crop classified separately.')
        grid = st.columns(4)
        for i, (_, r) in enumerate(view.head(40).iterrows()):
            im = Image.open(r['path']).convert('RGB')
            sx = 1.
            im.thumbnail((480, 480))
            boxes = json.loads(r['boxes']) if isinstance(r['boxes'], str) else []
            found = json.loads(r['detections']) if isinstance(r.get('detections'), str) and r['detections'] else None
            if boxes or found:
                with Image.open(r['path']) as full:
                    sx = im.width / full.width
                d = ImageDraw.Draw(im)
                for x, y, w, h in boxes:
                    d.rectangle([x * sx, y * sx, (x + w) * sx, (y + h) * sx], outline='yellow', width=2)
                for f in found or []:
                    x, y, w, h = f['box']
                    d.rectangle([x * sx, y * sx, (x + w) * sx, (y + h) * sx], outline='cyan', width=2)
                    d.text((x * sx + 3, y * sx + 2), f"{f.get('top', '?')} {f['score']:.2f}", fill='cyan')
            grid[i % 4].image(im, caption=f'{r["decision"]}: {r["top"]} {r["confidence"]:.2f} | truth {r["truth"]} | '
                                          f'{r["quality_flags"] if isinstance(r["quality_flags"], str) else "ok"}')
            if found is not None:
                grid[i % 4].caption(f'Detector: {len(found)} animal(s) ' + '; '.join(
                    f"{f.get('top', '?')} ({f.get('decision', '?')})" for f in found) + f' | annotated {len(boxes)}')
            grid[i % 4].caption(r['reason'])

# ------------------------------------------------------------------ clusters
with tabs[3]:
    st.markdown('Unfamiliar and ambiguous windows with biological evidence, grouped by HDBSCAN on the model\'s own embeddings. '
                'A cluster that recurs across recordings is stronger evidence than a single outlier. `recordings` counts independent files: '
                'repeated windows within one recording count once. Truth columns are for evaluation only.')
    if clusters.empty:
        st.info('No clusters formed (too few candidates).')
    else:
        st.dataframe(clusters, width='stretch', hide_index=True)
        cid = st.selectbox('Inspect cluster', clusters['cluster'])
        mem = audio[audio['cluster'] == cid].sort_values('novelty', ascending=False)
        g = st.columns(3)
        for i, (_, r) in enumerate(mem.head(6).iterrows()):
            g[i % 3].plotly_chart(spectrogram(media_path(r), r['time'], r['time'] + 2).update_layout(height=200),
                                  width='stretch', key=f'c{cid}{i}')
            g[i % 3].caption(f'{r["file"]} @ {r["time"]:.0f}s | truth: {r["truth"] or "unannotated"}')
    st.plotly_chart(px.scatter(audio.sample(min(len(audio), 4000), random_state=0), x='pc1', y='pc2', color='decision',
                               color_discrete_map=COLORS, hover_data=['file', 'time', 'labels', 'truth'], opacity=.6,
                               title='Learned audio embedding (PCA)').update_layout(height=450), width='stretch')

# ------------------------------------------------------------------ queue
with tabs[4]:
    q = audio[audio['priority'] > 0].sort_values('priority', ascending=False)
    st.markdown(f'**{len(q)} audio windows** need review, ranked by novelty, biological evidence, signal quality, '
                'recurrence across recordings and ecological surprise.')
    st.dataframe(q[['priority', 'file', 'time', 'decision', 'labels', 'reason', 'priority_reasons', 'cluster', 'truth']].head(200),
                 width='stretch', hide_index=True)
    if len(q):
        pick = st.selectbox('Open item', q.head(50).index, format_func=lambda i: f'{q.loc[i, "priority"]:.0f}  {q.loc[i, "file"]} @ {q.loc[i, "time"]:.0f}s')
        r = q.loc[pick]
        st.plotly_chart(spectrogram(media_path(r), max(0, r['time'] - 3), r['time'] + 5, audio[audio['file'] == r['file']],
                                    r['file'] if r['source'] == 'wgh' else None), width='stretch')
        st.audio(decode(media_path(r), r['time'], 2), sample_rate=SR)
        st.markdown(f'**Decision:** {r["decision"]}  \n**Why:** {r["reason"]}  \n**Priority:** {r["priority_reasons"]}  \n'
                    f'**Nearest training references:** {r["nearest"]}')
    if not images.empty:
        st.subheader('Images')
        st.dataframe(images[images['priority'] > 0].sort_values('priority', ascending=False)[
            ['priority', 'collection', 'file', 'decision', 'reason', 'nearest', 'truth']].head(50), width='stretch', hide_index=True)

# ------------------------------------------------------------------ fusion
with tabs[5]:
    f = json.loads((OUTPUTS / 'fusion.json').read_text()) if (OUTPUTS / 'fusion.json').exists() else {}
    if not f:
        st.info('Fusion needs the audio model and the iNaturalist image model.')
    else:
        st.markdown(f'**Event:** {f["event"]}. Source label: {f["source_label"]}. Audio and frame come from the same file, '
                    'so this is a genuine paired observation. Unrelated recordings and photos are never joined. '
                    'The visible animal is not assumed to be the caller: the sound may come from an animal off-screen.')
        a, b, c = st.columns([1, 1, 1])
        a.image(f['frame'], caption='Frame at 4 s')
        bars = pd.DataFrame([dict(modality=m, label=k, p=v) for m in ('audio', 'image') for k, v in f[f'{m}_evidence']['probs'].items()])
        b.plotly_chart(px.bar(bars, x='label', y='p', color='modality', barmode='group', title='Per-modality scores').update_layout(height=320),
                       width='stretch')
        for k, title in [('both', 'Audio + image'), ('audio_only', 'Image missing'), ('image_only', 'Audio missing')]:
            r = f[k]
            c.markdown(f'**{title}:** {r["decision"]}, {r["label"]} ({r["score"]:.2f}){" ⚠ conflict" if r["conflict"] else ""}')
            c.caption(' | '.join(r['reasons']))
    m = report('mammalps')
    if m:
        st.subheader('Measured fusion on synchronised audio + video (MammAlps official test split)')
        t = m['test']
        c = st.columns(6)
        for col, (k, label) in zip(c, [('audio_only', 'Audio only'), ('video_only', 'Video only'), ('fused', 'Fused'),
                                        ('fused_audio_missing', 'Fused, audio missing'), ('fused_video_missing', 'Fused, video missing'),
                                        ('chance_majority', 'Majority-class baseline')]):
            col.metric(label, f'{t[k]:.0%}')
        st.caption(f'{t["test_clips"]} test clips, {t["conflicts"]} modality conflicts, weights {t["weights"]}. {m["warning"]}')
        st.dataframe(load('mammalps_events.csv'), width='stretch', hide_index=True)

# ------------------------------------------------------------------ ecology
with tabs[6]:
    wgh = audio[audio['source'] == 'wgh'].copy()
    if not wgh.empty:
        wgh['hour'] = wgh['file'].str.split('_').str[4].str[:2].astype(int)
        det = wgh[wgh['decision'] == 'known'].assign(species=wgh['labels'].str.split('+')).explode('species')
        tru = wgh[wgh['truth'].fillna('') != ''].assign(species=wgh['truth'].str.split('+')).explode('species')
        l, r = st.columns(2)
        l.plotly_chart(px.histogram(det, x='hour', color='species', title='Model detections by hour (known species)')
                       .update_layout(height=330), width='stretch')
        r.plotly_chart(px.histogram(tru, x='hour', color='species', title='Expert-annotated windows by hour (ground truth)')
                       .update_layout(height=330), width='stretch')
        rich = wgh.groupby('file').agg(predicted_species=('labels', lambda s: len({x for v in s.dropna() for x in str(v).split('+') if x})),
                                       true_species=('truth', lambda s: len({x for v in s.dropna() for x in str(v).split('+') if x})),
                                       noise_share=('decision', lambda s: (s == 'noise / false detection').mean()),
                                       unfamiliar=('decision', lambda s: (s == 'potentially unfamiliar').sum()),
                                       rain_mm=('rain_mm', 'first')).reset_index()
        st.markdown('**Per-recording richness and noise** (predicted vs annotated species counts)')
        st.dataframe(rich, width='stretch', hide_index=True)
        if rich['rain_mm'].nunique() > 1:
            st.plotly_chart(px.scatter(rich, x='rain_mm', y='noise_share', title='Noise share vs daily rain'), width='stretch')
    g = json.loads((DATA / 'ecology/gbif-india.json').read_text(encoding='utf8'))['results']
    st.markdown('**Regional occurrence context** (GBIF, 300 bird records, Nilgiris box; uneven effort, not a census)')
    st.dataframe(pd.Series([x.get('species') for x in g]).value_counts().head(20).rename('records'), width='stretch')

# ------------------------------------------------------------------ live
with tabs[7]:
    st.markdown('Runs the locally trained models on an uploaded file now (live inference).')
    up = st.file_uploader('Audio (wav/flac/mp3) or image (jpg/png)', ['wav', 'flac', 'mp3', 'ogg', 'jpg', 'jpeg', 'png'])
    if up:
        from canopy.analysis.predict import AudioModel, ImageModel
        suffix = Path(up.name).suffix.lower()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(up.getvalue())
        if suffix in ('.jpg', '.jpeg', '.png'):
            src = st.selectbox('Image model', [s for s in ['caltech', 'swg', 'inaturalist'] if (MODELS / f'image_{s}.pt').exists()])
            st.image(tmp.name, width=480)
            rows, _ = st.cache_resource(ImageModel)(src).analyse([tmp.name])
            if (MODELS / 'detector.pt').exists() and src != 'inaturalist':
                from canopy.analysis.predict import AnimalDetector
                rows[0]['animals'] = st.cache_resource(AnimalDetector)().animals([tmp.name], st.cache_resource(ImageModel)(src))[0]
            st.json(rows[0])
        else:
            spec = logmel(decode(tmp.name))
            rows, _ = st.cache_resource(AudioModel)().analyse_spec(spec)
            df = pd.DataFrame(rows)
            st.plotly_chart(go.Figure(go.Heatmap(z=spec, x=np.arange(spec.shape[1]) / FPS, y=MEL_HZ, colorscale='Viridis', showscale=False))
                            .update_layout(height=300, yaxis_type='log'), width='stretch')
            st.dataframe(df[['time', 'decision', 'labels', 'reason', 'p_noise', 'p_bio', 'novelty', 'nearest']], width='stretch', hide_index=True)
