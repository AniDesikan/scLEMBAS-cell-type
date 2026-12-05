#!/usr/bin/env python
# coding: utf-8
import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))  # set SCL_ROOT to your work directory

# Given that the field has not converged on gold-standard assessment metrics, ere, we visualize the predictions in embedding space and assess via the "eyeball test". This tends to be reasonably indicative of model's predictive performance, though more qualitative than quantitative. 
# 
# We use PLS models fit on the specific test conditions from Notebook 06_PRELIM for visualization. 

# In[2]:


import warnings

warnings.resetwarnings()

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*__version__ is deprecated.*"
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"Observation names are not unique.*"
)

warnings.filterwarnings(
    "ignore",
    module=r"scanpy(\..*)?$"
)

warnings.filterwarnings(
    "ignore",
    module=r"anndata(\..*)?$"
)

warnings.filterwarnings("ignore", module=r"scanpy(\..*)?$")
warnings.filterwarnings("ignore", module=r"anndata(\..*)?$")
warnings.filterwarnings("ignore", message="Observation names are not unique.*")
warnings.filterwarnings("ignore", message="`__version__` is deprecated.*")
warnings.filterwarnings('ignore', category=FutureWarning, module='scanpy')
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

from anndata._warnings import ImplicitModificationWarning
warnings.filterwarnings(
    "ignore",
    category=ImplicitModificationWarning
)



# In[3]:


import os
import sys
import warnings
from contextlib import contextmanager
import copy

from tqdm import trange

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import cosine as cosine_distance


import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
sns.set_context(
    "paper",
    rc={
        "axes.labelsize": 18,
        "axes.titlesize": 20,
        "legend.fontsize": 12,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    }
)

import sys
sys.path.insert(1, '../../.')
from Kang_utils import all_data

sys.path.insert(1, '../../../.') 
from notebook_utils import get_split, pb_y_pred, load_test_tfadata, clear_adata

sclembas = SCL_ROOT + '/scLEMBAS'
sys.path.insert(1, os.path.join(sclembas))
from scLEMBAS import io
from scLEMBAS import latent_separation as ls
from scLEMBAS.metrics import distances


# In[4]:


seed = 888
data_path = SCL_ROOT + '/kang_runs/data'
author = 'Kang'

n_cores = 30
os.environ["OMP_NUM_THREADS"] = str(1)
os.environ["MKL_NUM_THREADS"] = str(1)
os.environ["OPENBLAS_NUM_THREADS"] = str(1)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(1)
os.environ["NUMEXPR_NUM_THREADS"] = str(1)


# In[5]:


(sn_ppis, tf_adata, adata, expr, source_label, target_label, weight_label, 
 stimulation_label, inhibition_label, cat_col, pert_col) = all_data

merged_adatas = io.read_pickled_object(
    os.path.join(data_path, 'processed', '{}_scLEMBAS_model_predictions.pickle'.format(author))
)


# In[6]:


n_folds = 5
ls_label_dict = {
    'pls': 'LV', 
    'pca': 'PC'
}


# # Test Predictions

# In[7]:


def plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()

        viz_df[group_col] = viz_df[group_col].str.replace(r', CTRL$', ', IFN\u03B2\u207B', regex=True)
        viz_df[group_col] = viz_df[group_col].str.replace(r', STIM$', ', IFN\u03B2\u207A', regex=True)
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(
            viz_df[group_col],
            categories=cats,
            ordered=True
        )

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---

        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            # too few points
            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            # singular / near-singular geometry (no 2D contour possible)
            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data = viz_df_kde,
                        x = '{}1'.format(ls_label_dict[ls]),
                        y = '{}2'.format(ls_label_dict[ls]),
                        hue = group_col, fill = False, levels = 5,
                        warn_singular = False,
                        ax = ax[i])

        # scatter overlay for small / singular groups (so they never disappear)
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s = 9, alpha = 0.8,
                          color = color_map[cat])

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

        # right-side y-axis labels only on final column
        if is_last_col:
            ax_r = ax[i].twinx()                 
            ax_r.set_ylabel(adata_type, labelpad = 20)
            ax_r.set_yticks([])              
            ax_r.tick_params(right=False)
            ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

    # ensure smae bounds (robust quantiles)
    xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

    q_lo = 0.005
    q_hi = 0.995

    for (adata_type, adata) in adata_dict.items():
        X = adata.obsm['X_{}'.format(ls)]

        x_lo = np.quantile(X[:, 0], q_lo)
        x_hi = np.quantile(X[:, 0], q_hi)
        y_lo = np.quantile(X[:, 1], q_lo)
        y_hi = np.quantile(X[:, 1], q_hi)

        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi

    # small padding
    pad = 0.15
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin = xmin - dx
    xmax = xmax + dx
    ymin = ymin - dy
    ymax = ymax + dy

    for j in range(2):
        ax[j].set_xlim(xmin, xmax)
        ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color = color, lw = 2))
        labels.append(cat)
    ax[0].legend(handles = handles, labels = labels, title = '')

    return cats


# In[8]:


from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, VPacker, TextArea, DrawingArea
from matplotlib.lines import Line2D
import matplotlib as mpl


def legend_last_char_big(ax, cats, colors, loc="upper left",
                         base_fs=11, last_fs=16, sep=2,
                         frameon=True, alpha=0.3):
    rows = []

    for cat, color in zip(cats, colors):
        cat = "" if cat is None else str(cat)
        if len(cat) == 0:
            prefix, last = "", ""
        else:
            prefix, last = cat[:-1], cat[-1]

        # line sample
        da = DrawingArea(18, 10, 0, 0)
        da.add_artist(Line2D([0, 18], [5, 5], color=color, lw=2))

        # label: prefix + larger last character
        t_prefix = TextArea(prefix, textprops=dict(size=base_fs))
        t_last   = TextArea(last,   textprops=dict(size=last_fs))
        label = HPacker(children=[t_prefix, t_last], align="baseline", pad=0, sep=0)

        row = HPacker(children=[da, label], align="center", pad=0, sep=6)
        rows.append(row)

    box = VPacker(children=rows, align="left", pad=0, sep=sep)
    anchored = AnchoredOffsetbox(loc=loc, child=box, frameon=frameon, borderpad=0.4)
    ax.add_artist(anchored)

    if frameon:
        anchored.patch.set_alpha(alpha)

    return anchored


def plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()

        viz_df[group_col] = viz_df[group_col].str.replace(r', CTRL$', ', IFN\u03B2\u207B', regex=True)
        viz_df[group_col] = viz_df[group_col].str.replace(r', STIM$', ', IFN\u03B2\u207A', regex=True)
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(
            viz_df[group_col],
            categories=cats,
            ordered=True
        )

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---

        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            # too few points
            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            # singular / near-singular geometry (no 2D contour possible)
            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data = viz_df_kde,
                        x = '{}1'.format(ls_label_dict[ls]),
                        y = '{}2'.format(ls_label_dict[ls]),
                        hue = group_col, fill = False, levels = 5,
                        warn_singular = False,
                        ax = ax[i])

        # scatter overlay for small / singular groups (so they never disappear)
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s = 12, alpha = 0.9,
                          color = color_map[cat])

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

        # right-side y-axis labels only on final column
        if is_last_col:
            ax_r = ax[i].twinx()                 
            ax_r.set_ylabel(adata_type, labelpad = 20)
            ax_r.set_yticks([])              
            ax_r.tick_params(right=False)
            ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

    # ensure smae bounds (robust quantiles)
    xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

    q_lo = 0.005
    q_hi = 0.995

    for (adata_type, adata) in adata_dict.items():
        X = adata.obsm['X_{}'.format(ls)]

        x_lo = np.quantile(X[:, 0], q_lo)
        x_hi = np.quantile(X[:, 0], q_hi)
        y_lo = np.quantile(X[:, 1], q_lo)
        y_hi = np.quantile(X[:, 1], q_hi)

        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi

    # small padding
    pad = 0.15
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin = xmin - dx
    xmax = xmax + dx
    ymin = ymin - dy
    ymax = ymax + dy

    for j in range(2):
        ax[j].set_xlim(xmin, xmax)
        ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color = color, lw = 2))
        labels.append(cat)

#     ax[0].legend(handles = handles, labels = labels, title = '')
    legend_last_char_big(ax[0], cats, palette, base_fs=11, last_fs=18, loc="upper left", alpha = 0.3)

    return cats


# In[9]:


def pca_projections(tf_adata_actual, tf_adata_predicted, baseline = False):    
    if not baseline:
        tf_adata_actual = clear_adata(tf_adata_actual)
        tf_adata_predicted = clear_adata(tf_adata_predicted)

    X_actual_pca = ls.project_to_pca(tf_adata_actual.X, tf_adata)
    tf_adata_actual.obsm['X_pca'] = X_actual_pca

    X_pred_pca = ls.project_to_pca(tf_adata_predicted.X, tf_adata)
    tf_adata_predicted.obsm['X_pca'] = X_pred_pca

    return tf_adata_actual, tf_adata_predicted

# redfine plotting with this additional step
def plot_fold_column(fold, ls, group_col, ax, min_points_kde = 75, is_last_col = False):
    tf_adata_actual, tf_adata_predicted = load_test_tfadata(fold, author, merged_adatas, tf_adata)
    tf_adata_actual, tf_adata_predicted = pca_projections(tf_adata_actual, tf_adata_predicted, baseline = False)
    cats = plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde, is_last_col)
    return cats


# In[105]:


fig, ax = plt.subplots(nrows = 2, ncols = n_folds,
                       figsize = (5 * n_folds, 10),
                       constrained_layout = True)
if n_folds == 1:
    ax = np.array(ax).reshape(2, 1)

for fold in trange(n_folds):
    plot_fold_column(fold = fold,
                     ls = 'pca',
                     group_col = 'condition',
                     ax = ax[:, fold],
                     min_points_kde = 50, 
                     is_last_col = (fold == n_folds - 1))

for i in range(ax.shape[0]): 
    for j in range(ax.shape[1]):
        if j == 0:
            ax[i, j].set_ylabel('PC2')
        else:
            ax[i,j].set_ylabel('')

        if i == (ax.shape[0]) - 1:
            ax[i, j].set_xlabel('PC1')
        else:
            ax[i,j].set_xlabel('')


# These visuals demonstrate the decent relative positioning of condition-specific test predictions relative to actual. 

# For the paper:

# In[ ]:


ls_label_dict = {
    'pls': 'PLS', 
    'pca': 'PC'
}



# In[34]:


# KDE version

def plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()

        viz_df[group_col] = viz_df[group_col].str.replace(r', CTRL$', ', IFN\u03B2\u207B', regex=True)
        viz_df[group_col] = viz_df[group_col].str.replace(r', STIM$', ', IFN\u03B2\u207A', regex=True)
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(
            viz_df[group_col],
            categories=cats,
            ordered=True
        )

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---

        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            # too few points
            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            # singular / near-singular geometry (no 2D contour possible)
            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data = viz_df_kde,
                        x = '{}1'.format(ls_label_dict[ls]),
                        y = '{}2'.format(ls_label_dict[ls]),
                        hue = group_col, fill = False, levels = 5,
                        warn_singular = False,
                        ax = ax[i])

        # scatter overlay for small / singular groups (so they never disappear)
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s = 12, alpha = 0.9,
                          color = color_map[cat])

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

        # right-side y-axis labels only on final column
#         if is_last_col:
#             ax_r = ax[i].twinx()                 
#             ax_r.set_ylabel(adata_type, labelpad = 20)
#             ax_r.set_yticks([])              
#             ax_r.tick_params(right=False)
#             ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

    # ensure smae bounds (robust quantiles)
    xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

    q_lo = 0.005
    q_hi = 0.995

    for (adata_type, adata) in adata_dict.items():
        X = adata.obsm['X_{}'.format(ls)]

        x_lo = np.quantile(X[:, 0], q_lo)
        x_hi = np.quantile(X[:, 0], q_hi)
        y_lo = np.quantile(X[:, 1], q_lo)
        y_hi = np.quantile(X[:, 1], q_hi)

        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi

    # small padding
    pad = 0.15
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin = xmin - dx
    xmax = xmax + dx
    ymin = ymin - dy
    ymax = ymax + dy

    for j in range(2):
        ax[j].set_xlim(xmin, xmax)
        ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color = color, lw = 2))
        labels.append(cat)
    ax[0].legend(handles = handles, labels = labels, title = '')

    return cats

def pca_projections(tf_adata_actual, tf_adata_predicted, baseline = False):    
    if not baseline:
        tf_adata_actual = clear_adata(tf_adata_actual)
        tf_adata_predicted = clear_adata(tf_adata_predicted)

    X_actual_pca = ls.project_to_pca(tf_adata_actual.X, tf_adata)
    tf_adata_actual.obsm['X_pca'] = X_actual_pca

    X_pred_pca = ls.project_to_pca(tf_adata_predicted.X, tf_adata)
    tf_adata_predicted.obsm['X_pca'] = X_pred_pca

    return tf_adata_actual, tf_adata_predicted

# # redfine plotting with this additional step
# def plot_fold_column(fold, ls, group_col, ax, min_points_kde = 75, is_last_col = False):
#     tf_adata_actual, tf_adata_predicted = load_test_tfadata(fold, author, merged_adatas, tf_adata)
#     tf_adata_actual, tf_adata_predicted = pca_projections(tf_adata_actual, tf_adata_predicted, baseline = False)
#     cats = plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
#                      ls, group_col, ax, min_points_kde, is_last_col)
#     return cats

def plot_fold_column(fold, ls, group_col, ax, min_points_kde=75, is_last_col=False):
    tf_adata_actual, tf_adata_predicted = load_test_tfadata(fold, author, merged_adatas, tf_adata)
    tf_adata_actual, tf_adata_predicted = pca_projections(tf_adata_actual, tf_adata_predicted, baseline=False)
    cats, handles, labels, palette = plot_fold_column_(
        tf_adata_actual, tf_adata_predicted, fold,
        ls, group_col, ax, min_points_kde, is_last_col
    )
    return cats, handles, labels, palette


def legend_last_char_big(ax, cats, colors, loc="upper left",
                         base_fs=11, last_fs=16, sep=2,
                         frameon=True, alpha=0.3):
    rows = []

    for cat, color in zip(cats, colors):
        cat = "" if cat is None else str(cat)
        if len(cat) == 0:
            prefix, last = "", ""
        else:
            prefix, last = cat[:-1], cat[-1]

        # line sample
        da = DrawingArea(18, 10, 0, 0)
        da.add_artist(Line2D([0, 18], [5, 5], color=color, lw=2))

        # label: prefix + larger last character
        t_prefix = TextArea(prefix, textprops=dict(size=base_fs))
        t_last   = TextArea(last,   textprops=dict(size=last_fs))
        label = HPacker(children=[t_prefix, t_last], align="baseline", pad=0, sep=0)

        row = HPacker(children=[da, label], align="center", pad=0, sep=6)
        rows.append(row)

    box = VPacker(children=rows, align="left", pad=0, sep=sep)
    anchored = AnchoredOffsetbox(loc=loc, child=box, frameon=frameon, borderpad=0.4)
    ax.add_artist(anchored)

    if frameon:
        anchored.patch.set_alpha(alpha)

    return anchored


def plot_fold_column_(tf_adata_actual, tf_adata_predicted, fold,
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()

        viz_df[group_col] = viz_df[group_col].str.replace(r', CTRL$', ', IFN\u03B2\u207B', regex=True)
        viz_df[group_col] = viz_df[group_col].str.replace(r', STIM$', ', IFN\u03B2\u207A', regex=True)
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(
            viz_df[group_col],
            categories=cats,
            ordered=True
        )

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---

        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            # too few points
            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            # singular / near-singular geometry (no 2D contour possible)
            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data = viz_df_kde,
                        x = '{}1'.format(ls_label_dict[ls]),
                        y = '{}2'.format(ls_label_dict[ls]),
                        hue = group_col, fill = False, levels = 5,
                        warn_singular = False,
                        ax = ax[i])

        # scatter overlay for small / singular groups (so they never disappear)
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s = 9, alpha = 0.8,
                          color = color_map[cat])

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

#         # right-side y-axis labels only on final column
#         if is_last_col:
#             ax_r = ax[i].twinx()                 
#             ax_r.set_ylabel(adata_type, labelpad = 20)
#             ax_r.set_yticks([])              
#             ax_r.tick_params(right=False)
#             ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

    # ensure smae bounds (robust quantiles)
    xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

    q_lo = 0.005
    q_hi = 0.995

    for (adata_type, adata) in adata_dict.items():
        X = adata.obsm['X_{}'.format(ls)]

        x_lo = np.quantile(X[:, 0], q_lo)
        x_hi = np.quantile(X[:, 0], q_hi)
        y_lo = np.quantile(X[:, 1], q_lo)
        y_hi = np.quantile(X[:, 1], q_hi)

        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi

    # small padding
    pad = 0.15
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin = xmin - dx
    xmax = xmax + dx
    ymin = ymin - dy
    ymax = ymax + dy

    for j in range(2):
        ax[j].set_xlim(xmin, xmax)
        ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color = color, lw = 2))
        labels.append(cat)

#     ax[0].legend(handles = handles, labels = labels, title = '')
#     legend_last_char_big(ax[0], cats, palette, base_fs=11, last_fs=18, loc="upper left", alpha = 0.3)

    return cats, handles, labels, palette


# In[41]:


# Scatter version

def plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()

        viz_df[group_col] = viz_df[group_col].str.replace(r', CTRL$', ', IFN\u03B2\u207B', regex=True)
        viz_df[group_col] = viz_df[group_col].str.replace(r', STIM$', ', IFN\u03B2\u207A', regex=True)
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(
            viz_df[group_col],
            categories=cats,
            ordered=True
        )

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---

        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            # too few points
            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            # singular / near-singular geometry (no 2D contour possible)
            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data = viz_df_kde,
                        x = '{}1'.format(ls_label_dict[ls]),
                        y = '{}2'.format(ls_label_dict[ls]),
                        hue = group_col, fill = False, levels = 5,
                        warn_singular = False,
                        ax = ax[i])

        # scatter overlay for small / singular groups (so they never disappear)
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s = 12, alpha = 0.9,
                          color = color_map[cat])

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

        # right-side y-axis labels only on final column
#         if is_last_col:
#             ax_r = ax[i].twinx()                 
#             ax_r.set_ylabel(adata_type, labelpad = 20)
#             ax_r.set_yticks([])              
#             ax_r.tick_params(right=False)
#             ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

    # ensure smae bounds (robust quantiles)
    xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

    q_lo = 0.005
    q_hi = 0.995

    for (adata_type, adata) in adata_dict.items():
        X = adata.obsm['X_{}'.format(ls)]

        x_lo = np.quantile(X[:, 0], q_lo)
        x_hi = np.quantile(X[:, 0], q_hi)
        y_lo = np.quantile(X[:, 1], q_lo)
        y_hi = np.quantile(X[:, 1], q_hi)

        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi

    # small padding
    pad = 0.15
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin = xmin - dx
    xmax = xmax + dx
    ymin = ymin - dy
    ymax = ymax + dy

    for j in range(2):
        ax[j].set_xlim(xmin, xmax)
        ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color = color, lw = 2))
        labels.append(cat)
    ax[0].legend(handles = handles, labels = labels, title = '')

    return cats

def pca_projections(tf_adata_actual, tf_adata_predicted, baseline = False):    
    if not baseline:
        tf_adata_actual = clear_adata(tf_adata_actual)
        tf_adata_predicted = clear_adata(tf_adata_predicted)

    X_actual_pca = ls.project_to_pca(tf_adata_actual.X, tf_adata)
    tf_adata_actual.obsm['X_pca'] = X_actual_pca

    X_pred_pca = ls.project_to_pca(tf_adata_predicted.X, tf_adata)
    tf_adata_predicted.obsm['X_pca'] = X_pred_pca

    return tf_adata_actual, tf_adata_predicted

# # redfine plotting with this additional step
# def plot_fold_column(fold, ls, group_col, ax, min_points_kde = 75, is_last_col = False):
#     tf_adata_actual, tf_adata_predicted = load_test_tfadata(fold, author, merged_adatas, tf_adata)
#     tf_adata_actual, tf_adata_predicted = pca_projections(tf_adata_actual, tf_adata_predicted, baseline = False)
#     cats = plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
#                      ls, group_col, ax, min_points_kde, is_last_col)
#     return cats

def plot_fold_column(fold, ls, group_col, ax, min_points_kde=75, is_last_col=False):
    tf_adata_actual, tf_adata_predicted = load_test_tfadata(fold, author, merged_adatas, tf_adata)
    tf_adata_actual, tf_adata_predicted = pca_projections(tf_adata_actual, tf_adata_predicted, baseline=False)
    cats, handles, labels, palette = plot_fold_column_(
        tf_adata_actual, tf_adata_predicted, fold,
        ls, group_col, ax, min_points_kde, is_last_col
    )
    return cats, handles, labels, palette


def legend_last_char_big(ax, cats, colors, loc="upper left",
                         base_fs=11, last_fs=16, sep=2,
                         frameon=True, alpha=0.3):
    rows = []

    for cat, color in zip(cats, colors):
        cat = "" if cat is None else str(cat)
        if len(cat) == 0:
            prefix, last = "", ""
        else:
            prefix, last = cat[:-1], cat[-1]

        # line sample
        da = DrawingArea(18, 10, 0, 0)
        da.add_artist(Line2D([0, 18], [5, 5], color=color, lw=2))

        # label: prefix + larger last character
        t_prefix = TextArea(prefix, textprops=dict(size=base_fs))
        t_last   = TextArea(last,   textprops=dict(size=last_fs))
        label = HPacker(children=[t_prefix, t_last], align="baseline", pad=0, sep=0)

        row = HPacker(children=[da, label], align="center", pad=0, sep=6)
        rows.append(row)

    box = VPacker(children=rows, align="left", pad=0, sep=sep)
    anchored = AnchoredOffsetbox(loc=loc, child=box, frameon=frameon, borderpad=0.4)
    ax.add_artist(anchored)

    if frameon:
        anchored.patch.set_alpha(alpha)

    return anchored


def plot_fold_column_(tf_adata_actual, tf_adata_predicted, fold,
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False,
                     shuffle_seed = 0):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()

        viz_df[group_col] = viz_df[group_col].str.replace(r', CTRL$', ', IFN\u03B2\u207B', regex=True)
        viz_df[group_col] = viz_df[group_col].str.replace(r', STIM$', ', IFN\u03B2\u207A', regex=True)
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(
            viz_df[group_col],
            categories=cats,
            ordered=True
        )

        # --- scatter all groups, shuffled so no category sits on top ---
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        plot_df = viz_df.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
        point_colors = [color_map[c] for c in plot_df[group_col]]

        ax[i].scatter(plot_df['{}1'.format(ls_label_dict[ls])],
                      plot_df['{}2'.format(ls_label_dict[ls])],
                      s = 9, alpha = 0.7,
                      c = point_colors)

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

#         # right-side y-axis labels only on final column
#         if is_last_col:
#             ax_r = ax[i].twinx()                 
#             ax_r.set_ylabel(adata_type, labelpad = 20)
#             ax_r.set_yticks([])              
#             ax_r.tick_params(right=False)
#             ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

    # ensure smae bounds (robust quantiles)
    xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

    q_lo = 0.005
    q_hi = 0.995

    for (adata_type, adata) in adata_dict.items():
        X = adata.obsm['X_{}'.format(ls)]

        x_lo = np.quantile(X[:, 0], q_lo)
        x_hi = np.quantile(X[:, 0], q_hi)
        y_lo = np.quantile(X[:, 1], q_lo)
        y_hi = np.quantile(X[:, 1], q_hi)

        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi

    # small padding
    pad = 0.15
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin = xmin - dx
    xmax = xmax + dx
    ymin = ymin - dy
    ymax = ymax + dy

    for j in range(2):
        ax[j].set_xlim(xmin, xmax)
        ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], marker='o', color='none',
                               markerfacecolor=color, markeredgecolor=color,
                               markersize=7))
        labels.append(cat)

#     ax[0].legend(handles = handles, labels = labels, title = '')
#     legend_last_char_big(ax[0], cats, palette, base_fs=11, last_fs=18, loc="upper left", alpha = 0.3)

    return cats, handles, labels, palette


# In[42]:


visual_fold = 0


# In[46]:


with sns.plotting_context(
    "paper",font_scale = 1.1,
    rc={
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
):

    ncols = 2
    nrows = 1

    fig, ax = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(10, 5),
        constrained_layout=True
    )

    # ensure 2D
    ax = np.array(ax).reshape(nrows, ncols)

    legend_handles, legend_labels, legend_palette = None, None, None

    # single fold now → pass both columns
    cats, handles, labels, palette = plot_fold_column(
        fold=visual_fold,
        ls='pca',
        group_col='condition',
        ax=ax[0, :],   # <-- key change
        min_points_kde=50,
        is_last_col=True
    )

    legend_handles, legend_labels, legend_palette = handles, labels, palette

    # labeling (now iterate over columns only)
    for j in range(ax.shape[1]):
        if j == 0:
            ax[0, j].set_title('Actual')
            ax[0, j].set_ylabel('PC2')
        else:
            ax[0, j].set_title('Predicted')
            ax[0, j].set_ylabel('PC2')

        ax[0, j].set_xlabel('PC1')

    # remove twin axes (now iterate over columns)
    for j in range(2):
        if hasattr(ax[0, j], 'right_ax'):
            twin_ax = ax[0, j].right_ax
            twin_ax.set_ylabel('')
            twin_ax.set_yticks([])
            twin_ax.tick_params(right=False, labelright=False)

    # figure legend (same)
    fig.legend(
        legend_handles, legend_labels,
        loc='center left',
        bbox_to_anchor=(-0.2, 0.75), #bbox_to_anchor=(-0.2, 0.8),   # adjust for horizontal layout
        frameon=True,
        title=''
    )
    fig.suptitle('{} Dataset'.format(author), fontsize = 16, fontweight = 'bold')

#     fig.savefig(
#         os.path.join(data_path, 'figures', '{}_fold{}_prediction_ls_example.png'.format(author, visual_fold + 1)),
#         dpi=600,
#         bbox_inches="tight"
#     )


# For consistency with McCauley, do with PLS:

# In[24]:


# as in Notebook 04
csw = {
    'max_components': 25 ,
    'metric': 'accuracy', 
    'method': 'elbow', 
    'n_folds': 5, 
    'seed': 888
}

assessment_kwargs = {
    'n_perm': 100, 
    'get_q2_pval': True, 
    'get_r2_pval': False, 
    'get_accuracy_pval': False,
    'n_folds': 5, 
    'seed': 888
}

def clear_adata(adata):
    for k in copy.deepcopy(adata.obsm.keys()):
        del adata.obsm[k]
    for k in copy.deepcopy(adata.varm.keys()):
        del adata.varm[k]
    for k in copy.deepcopy(adata.obsp.keys()):
        del adata.obsp[k]

    return adata

@contextmanager
def suppress_all_output():
    """
    Suppress stdout, stderr, warnings, tqdm, and most parallel chatter.
    """
    # save originals
    old_stdout = sys.stdout
    old_stderr = sys.stderr

    try:
        # redirect stdout / stderr
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')

        # silence warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # silence tqdm globally
            os.environ["TQDM_DISABLE"] = "1"

            yield

    finally:
        # restore
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = old_stdout
        sys.stderr = old_stderr

        os.environ.pop("TQDM_DISABLE", None)

def run_pls_(tf_adata_test, n_components = None):
    with suppress_all_output():
        models, X_pls = ls.pls_da(
            adata = tf_adata_test, 
            n_components = n_components, 
            assess = True, 
            enc_X = None, enc_Y = None, control_confounders = None, 
            separate_by = 'perturbation', # actually separating by condition 
            pert_col = pert_col, 
            cat_col = cat_col, 
            component_selection_kwargs = csw, 
            assessment_kwargs = assessment_kwargs, 
            n_cores = n_cores, 
            verbose = False
        )

    pls_model = models['pls_model']

    q2y_pval = pls_model.assessment_metrics['Q2Y']['pval']
    assert q2y_pval <= 0.05, 'The fit model is not significant for fold: {}'.format(fold)
    X_pls_transform = pls_model.transform(tf_adata_test.X)
    assert np.allclose(X_pls_transform, X_pls), 'Something is missing between model fit and transform'

    return pls_model

def condition_specific_PLS(fold, n_components = None, include_control = False, separate_by = 'condition'):
    """Fits PLS models specific to a fold test condition. Y-block is now condition rather than perturbation."""

    split = get_split(fold, author)
    test_conds = split['test_conds']
    if include_control:
        ctrl_conds = list(set('^'.join([tc.split('^')[0], ctrl_pert]) for tc in test_conds))
        test_conds += ctrl_conds

    test_cond_mask = tf_adata.obs.condition.isin(test_conds)
    tf_adata_test = tf_adata[test_cond_mask,:].copy()

    tf_adata_test = clear_adata(tf_adata_test)

    # hacky way of running ls.pls_da, that only allows pert_col or cat_col
    tf_adata_test.obs[pert_col] = tf_adata_test.obs[separate_by].copy()

    pls_model = run_pls_(tf_adata_test = tf_adata_test, n_components = n_components)

    return pls_model


fn = os.path.join(data_path, 'interim', '{}_test_condition_PLS_models.pickle'.format(author))
if not os.path.isfile(fn):
    condition_specific_pls_models = {}
    for fold in trange(5):
        condition_specific_pls_models[fold] = condition_specific_PLS(fold, n_components = None, include_control = False)

    io.write_pickled_object(
        condition_specific_pls_models,
        fn
    )
    cspm = condition_specific_pls_models
else:
    cspm = io.read_pickled_object(os.path.join(data_path, 'interim', '{}_test_condition_PLS_models.pickle'.format(author)))


# In[35]:


def subsample_viz_df(viz_df, group_col, cats, frac=0.15, min_keep=50, exempt_cats=None):
    """
    Randomly subsample each group in viz_df, keeping at least min_keep points.
    Groups in exempt_cats are left untouched.
    """
    exempt_cats = exempt_cats or []
    parts = []
    for cat in cats:
        tmp = viz_df[viz_df[group_col] == cat]
        if cat in exempt_cats:
            parts.append(tmp)
        else:
            n_keep = max(min_keep, int(len(tmp) * frac))
            parts.append(tmp.sample(n=min(n_keep, len(tmp)), random_state=0))
    return pd.concat(parts)


def plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde = 75, is_last_col = False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()
        viz_df[group_col].apply
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(viz_df[group_col],
                                           categories = cats, ordered = True)

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---

        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            # too few points
            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            # singular / near-singular geometry (no 2D contour possible)
            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data = viz_df_kde,
                        x = '{}1'.format(ls_label_dict[ls]),
                        y = '{}2'.format(ls_label_dict[ls]),
                        hue = group_col, fill = False, levels = 5,
                        warn_singular = False,
                        ax = ax[i])

        # scatter overlay for small / singular groups (so they never disappear)
        palette = sns.color_palette(n_colors = len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s = 9, alpha = 0.9,
                          color = color_map[cat])

        # titles: only top row
        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        # clear seaborn auto-legend
        ax[i].legend_.remove() if ax[i].legend_ is not None else None

#         # right-side y-axis labels only on final column
#         if is_last_col:
#             ax_r = ax[i].twinx()                 
#             ax_r.set_ylabel(adata_type, labelpad = 20)
#             ax_r.set_yticks([])              
#             ax_r.tick_params(right=False)
#             ax_r.spines['right'].set_visible(False)
#         else:
#             ax[i].set_ylabel('')

#     # ensure same bounds (robust quantiles)
#     xmin, xmax, ymin, ymax = np.inf, -np.inf, np.inf, -np.inf

#     q_lo = 0.005
#     q_hi = 0.995

#     for (adata_type, adata) in adata_dict.items():
#         X = adata.obsm['X_{}'.format(ls)]

#         x_lo = np.quantile(X[:, 0], q_lo)
#         x_hi = np.quantile(X[:, 0], q_hi)
#         y_lo = np.quantile(X[:, 1], q_lo)
#         y_hi = np.quantile(X[:, 1], q_hi)

#         if x_lo < xmin:
#             xmin = x_lo
#         if x_hi > xmax:
#             xmax = x_hi
#         if y_lo < ymin:
#             ymin = y_lo
#         if y_hi > ymax:
#             ymax = y_hi

#     # small padding
#     pad = 0.15
#     dx = (xmax - xmin) * pad
#     dy = (ymax - ymin) * pad
#     xmin = xmin - dx
#     xmax = xmax + dx
#     ymin = ymin - dy
#     ymax = ymax + dy

#     for j in range(2):
#         ax[j].set_xlim(xmin, xmax)
#         ax[j].set_ylim(ymin, ymax)

    # legend (only once per column, on top axis)
    handles = []
    labels = []
    palette = sns.color_palette(n_colors = len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color = color, lw = 2))
        labels.append(cat)
    ax[0].legend(handles = handles, labels = labels, title = '')

    return cats


def plot_fold_column_(tf_adata_actual, tf_adata_predicted,
                     ls, group_col, ax, min_points_kde=75, is_last_col=False):

    adata_dict = {
        'Actual': tf_adata_actual,
        'Predicted': tf_adata_predicted
    }

    cats = None

    for (i, (adata_type, adata)) in enumerate(adata_dict.items()):

        viz_df = pd.DataFrame(adata.obsm['X_{}'.format(ls)])
        viz_df.columns = ['{}{}'.format(ls_label_dict[ls], i+1) for i in range(viz_df.shape[1])]

        viz_df[group_col] = adata.obs[group_col].astype(str).apply(lambda x: x.replace('^', ', ')).tolist()
        cats = sorted(viz_df[group_col].unique())
        viz_df[group_col] = pd.Categorical(viz_df[group_col],
                                           categories=cats, ordered=True)

        # --- sparsify: subsample all groups except 'Goblet, IL13' in non-Predicted panels ---
        viz_df = subsample_viz_df(
            viz_df, group_col, cats,
            frac=0.15,
            min_keep=50,
            exempt_cats=['Goblet, IL13'] if adata_type == 'Predicted' else []
        )

        # --- KDE for groups that can support it; scatter fallback for tiny / singular groups ---
        small_cats = []
        for cat in cats:
            tmp = viz_df[viz_df[group_col] == cat]

            if tmp.shape[0] < min_points_kde:
                small_cats.append(cat)
                continue

            xvar = np.var(tmp['{}1'.format(ls_label_dict[ls])].values)
            yvar = np.var(tmp['{}2'.format(ls_label_dict[ls])].values)
            if (xvar <= 1e-12) or (yvar <= 1e-12):
                small_cats.append(cat)

        viz_df_kde = viz_df[~viz_df[group_col].isin(small_cats)]

        if viz_df_kde.shape[0] > 0:
            sns.kdeplot(data=viz_df_kde,
                        x='{}1'.format(ls_label_dict[ls]),
                        y='{}2'.format(ls_label_dict[ls]),
                        hue=group_col, fill=False, levels=5,
                        warn_singular=False,
                        ax=ax[i])

        palette = sns.color_palette(n_colors=len(cats))
        color_map = {cat: color for (cat, color) in zip(cats, palette)}

        for cat in small_cats:
            tmp = viz_df[viz_df[group_col] == cat]
            ax[i].scatter(tmp['{}1'.format(ls_label_dict[ls])],
                          tmp['{}2'.format(ls_label_dict[ls])],
                          s=9, alpha=0.9,
                          color=color_map[cat])

        if i == 0:
            ax[i].set_title('Fold: {}'.format(fold + 1))
        else:
            ax[i].set_title('')

        ax[i].legend_.remove() if ax[i].legend_ is not None else None

#         if is_last_col:
#             ax_r = ax[i].twinx()
#             ax_r.set_ylabel(adata_type, labelpad=20)
#             ax_r.set_yticks([])
#             ax_r.tick_params(right=False)
#             ax_r.spines['right'].set_visible(False)

    # legend
    handles = []
    labels = []
    palette = sns.color_palette(n_colors=len(cats))
    for color, cat in zip(palette, cats):
        handles.append(Line2D([0], [0], color=color, lw=2))
        labels.append(cat)
    ax[0].legend(handles=handles, labels=labels, title='')

    return cats



def clear_tfadata(tf_adata_actual, tf_adata_predicted):
    cols = [pert_col, cat_col, 'condition', 'batch', 'barcode']
    tf_adata_actual.obs = tf_adata_actual.obs[cols].copy()
    tf_adata_predicted.obs = tf_adata_predicted.obs[cols].copy()

#     del tf_adata_actual.obsm['X_pls'], tf_adata_actual.obsm['X_umap_pls']
#     del tf_adata_predicted.obsm['X_pls'], tf_adata_predicted.obsm['X_umap_pls']

    return tf_adata_actual, tf_adata_predicted


def test_condition_specific_pls_fits(tf_adata_actual, tf_adata_predicted, fold, baseline = False):
    """Refits PLS on the only the actual test conditions specifically separated by condition, 
    rather than on all data separated by perturbation """

    if not baseline:
        tf_adata_actual, tf_adata_predicted = clear_tfadata(tf_adata_actual, tf_adata_predicted)
    pls_model = cspm[fold]

    X_actual_pls = pls_model.transform(tf_adata_actual.X)
    tf_adata_actual.obsm['X_pls'] = X_actual_pls

    X_pred_pls = pls_model.transform(tf_adata_predicted.X)
    tf_adata_predicted.obsm['X_pls'] = X_pred_pls

    return tf_adata_actual, tf_adata_predicted

# redfine plotting with this additional step
def plot_fold_column(fold, ls, group_col, ax, min_points_kde = 75, is_last_col = False):
    tf_adata_actual, tf_adata_predicted = load_test_tfadata(fold, author, merged_adatas, tf_adata)
    tf_adata_actual, tf_adata_predicted = test_condition_specific_pls_fits(tf_adata_actual, tf_adata_predicted, fold, baseline = False)
    cats = plot_fold_column_(tf_adata_actual, tf_adata_predicted, 
                     ls, group_col, ax, min_points_kde, is_last_col)
    return cats


# In[54]:


visual_fold=2


# In[55]:


# sns.set_context(
#     "paper",
#     font_scale=1.1,
#     rc={
#         "legend.fontsize": 12,
#         "legend.title_fontsize": 13,
#     }
# )

##### PLOTTING #####
with sns.plotting_context(
    "paper",font_scale = 1.1,
    rc={
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
):
    fig, ax = plt.subplots(
        nrows=1, ncols=2,
        figsize=(10, 5),
        constrained_layout=True
    )

    ax = np.array(ax).reshape(1, 2)

    for fold in range(n_folds):
        if fold != visual_fold - 1:
            continue

        cats = plot_fold_column(          # <-- capture cats
            fold=fold,
            ls='pls',
            group_col='condition',
            ax=[ax[0, 0], ax[0, 1]],
            min_points_kde=1e6,
            is_last_col=True
        )

#     for i in range(ax.shape[0]):
#         for j in range(ax.shape[1]):
#             if j == 0:
#                 ax[i, j].set_ylabel('PLS2')
#             else:
#                 ax[i, j].set_ylabel('')

#             if i == ax.shape[0] - 1:
#                 ax[i, j].set_xlabel('PLS1')
#             else:
#                 ax[i, j].set_xlabel('')

    for i in range(ax.shape[0]):
            for j in range(ax.shape[1]):
                ax[i, j].set_ylabel('LV2')          # both panels, was 'PLS2' / ''
                if i == ax.shape[0] - 1:
                    ax[i, j].set_xlabel('LV1')      # was 'PLS1'
                else:
                    ax[i, j].set_xlabel('')

    for j in range(2):
        ax[0, j].set_title('Actual' if j == 0 else 'Predicted')

    # --- (1) grab legend from ax[0,0] and (2) swap line handles → scatter markers ---
    src_legend = ax[0, 0].get_legend()
    if src_legend is not None:
        labels = [t.get_text() for t in src_legend.get_texts()]
        orig_colors = [h.get_color() for h in src_legend.legend_handles]

        scatter_handles = [
            Line2D([0], [0],
                   marker='o', color='none',
                   markerfacecolor=c, markeredgecolor=c,
                   markersize=7)
            for c in orig_colors
        ]

        # remove the panel legend
        src_legend.remove()

        # place as figure legend, outside left
        fig.legend(
            handles=scatter_handles,
            labels=labels,
            title='',
            loc='center left',
            bbox_to_anchor=(-0.2, 0.75),   # nudge left of the figure
        )

    fig.suptitle('{} Dataset'.format(author), fontsize = 16, fontweight = 'bold')
    fig.savefig(
        os.path.join(data_path, 'figures', '{}_fold{}_prediction_ls_example.png'.format(author, visual_fold - 1)),
        dpi=600,
        bbox_inches="tight"
    )
    plt.show()

    ("")

