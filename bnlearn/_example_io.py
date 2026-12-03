"""Example model/data creation and loading utilities for bnlearn."""

import os
import pandas as pd
import datazets as dz

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD


# %% Continuous garden example
def _example_garden_model(with_cpt=True):
    """Create a Linear Gaussian Bayesian Network for the garden example."""
    from pgmpy.models import LinearGaussianBayesianNetwork
    from pgmpy.factors.continuous import LinearGaussianCPD

    model = LinearGaussianBayesianNetwork([
        ('Cloud', 'Sun'),
        ('Cloud', 'Rain'),
        ('Sun', 'Temp'),
        ('Temp', 'Soil'),
        ('Rain', 'Soil'),
    ])

    if with_cpt:
        cpd_cloud = LinearGaussianCPD(variable='Cloud', beta=[0], std=1)
        cpd_sun = LinearGaussianCPD(variable='Sun', beta=[0, -0.8], std=1, evidence=['Cloud'])
        cpd_rain = LinearGaussianCPD(variable='Rain', beta=[0, 0.7], std=1, evidence=['Cloud'])
        cpd_temp = LinearGaussianCPD(variable='Temp', beta=[0, 0.9], std=1, evidence=['Sun'])
        cpd_soil = LinearGaussianCPD(variable='Soil', beta=[0, 0.6, 0.8], std=1, evidence=['Temp', 'Rain'])
        model.add_cpds(cpd_cloud, cpd_sun, cpd_rain, cpd_temp, cpd_soil)

    return model


# %% Discrete sprinkler example
def _example_sprinkler_model(with_cpt=True):
    """Create DAG-model for the sprinkler example."""
    model = DiscreteBayesianNetwork([
        ('Cloudy', 'Sprinkler'),
        ('Cloudy', 'Rain'),
        ('Sprinkler', 'Wet_Grass'),
        ('Rain', 'Wet_Grass'),
    ])

    if with_cpt:
        cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.5], [0.5]])
        cpt_sprinkler = TabularCPD(
            variable='Sprinkler',
            variable_card=2,
            values=[[0.5, 0.9], [0.5, 0.1]],
            evidence=['Cloudy'],
            evidence_card=[2],
        )
        cpt_rain = TabularCPD(
            variable='Rain',
            variable_card=2,
            values=[[0.8, 0.2], [0.2, 0.8]],
            evidence=['Cloudy'],
            evidence_card=[2],
        )
        cpt_wet_grass = TabularCPD(
            variable='Wet_Grass',
            variable_card=2,
            values=[[1, 0.1, 0.1, 0.01], [0, 0.9, 0.9, 0.99]],
            evidence=['Sprinkler', 'Rain'],
            evidence_card=[2, 2],
        )
        model.add_cpds(cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass)

    return model


# %% Continuous house_property example

def _example_house_model(with_cpt=True):
    """Create a Linear Gaussian Bayesian Network for the house property example."""
    from pgmpy.models import LinearGaussianBayesianNetwork
    from pgmpy.factors.continuous import LinearGaussianCPD

    model_edges = [
        ('land_area', 'house_size'),
        ('land_area', 'garden_size'),
        ('house_size', 'energy_cost'),
        ('house_size', 'house_value'),
        ('garden_size', 'house_value'),
        ('house_size', 'maintenance_cost'),
        ('garden_size', 'maintenance_cost'),
    ]
    model = LinearGaussianBayesianNetwork(model_edges)

    if with_cpt:
        cpd_land_area = LinearGaussianCPD(variable='land_area', beta=[575], std=245.52)
        cpd_house_size = LinearGaussianCPD(variable='house_size', beta=[70, 0.25], std=8.66, evidence=['land_area'])
        cpd_garden_size = LinearGaussianCPD(variable='garden_size', beta=[-20, 0.50], std=17.32, evidence=['land_area'])
        cpd_energy_cost = LinearGaussianCPD(variable='energy_cost', beta=[450, 18], std=173.21, evidence=['house_size'])
        cpd_house_value = LinearGaussianCPD(
            variable='house_value',
            beta=[100000, 3200, 250],
            std=28867.51,
            evidence=['house_size', 'garden_size'],
        )
        cpd_maintenance_cost = LinearGaussianCPD(
            variable='maintenance_cost',
            beta=[500, 12, 4],
            std=230.94,
            evidence=['house_size', 'garden_size'],
        )
        model.add_cpds(
            cpd_land_area,
            cpd_house_size,
            cpd_garden_size,
            cpd_energy_cost,
            cpd_house_value,
            cpd_maintenance_cost,
        )

    return model


def _example_house_property_adjmat_true():
    """Return the true weighted adjacency matrix for house_property."""
    nodes = [
        'land_area',
        'house_size',
        'garden_size',
        'energy_cost',
        'house_value',
        'maintenance_cost',
    ]

    adjmat_true = pd.DataFrame(0.0, index=nodes, columns=nodes)
    adjmat_true.loc['land_area', 'house_size'] = 0.25
    adjmat_true.loc['land_area', 'garden_size'] = 0.50
    adjmat_true.loc['house_size', 'energy_cost'] = 18
    adjmat_true.loc['house_size', 'house_value'] = 3200
    adjmat_true.loc['garden_size', 'house_value'] = 250
    adjmat_true.loc['house_size', 'maintenance_cost'] = 12
    adjmat_true.loc['garden_size', 'maintenance_cost'] = 4
    return adjmat_true


def import_DAG(filepath='sprinkler', CPD=True, checkmodel=True, fetch_fn=None, logger=None):
    """Deprecated. Use `bn.fetch()` instead."""
    if logger is not None:
        logger.warning(
            "import_DAG() is deprecated and will be removed in a future version. "
            "Use bn.fetch() instead."
        )
    return fetch_fn(name=filepath, with_cpt=CPD, checkmodel=checkmodel)


def example(data='sprinkler', url=None, sep=',', n=10000, fetch_fn=None, logger=None):
    """Deprecated. Use `bn.fetch(..., as_dataframe=True)` instead."""
    if logger is not None:
        logger.warning(
            "example() is deprecated and will be removed in a future version. "
            "Use bn.fetch(name, as_dataframe=True) instead."
        )
    return fetch_fn(name=data, as_dataframe=True, n=n, url=url, sep=sep)


def fetch(
    name='sprinkler',
    as_dataframe=False,
    n=10000,
    with_cpt=True,
    checkmodel=True,
    url=None,
    sep=',',
    noise='gaussian',
    seed=None,
    logger=None,
    sampling_fn=None,
    bif_loader_fn=None,
    dag2adjmat_fn=None,
    check_model_fn=None,
    print_cpd_fn=None,
):
    """Load example models or datasets."""
    if sampling_fn is None or bif_loader_fn is None or dag2adjmat_fn is None:
        raise ValueError('[bnlearn] >Missing required fetch dependencies.')

    if (noise != 'gaussian' or seed is not None) and not (as_dataframe and name in ['garden', 'house_property']):
        raise ValueError("[bnlearn] >The parameters noise and seed are only supported with name in ['garden', 'house_property'] and as_dataframe=True.")

    if as_dataframe:
        if name in ['alarm', 'andes', 'asia', 'sachs', 'water']:
            try:
                model_dict = fetch(
                    name=name,
                    as_dataframe=False,
                    with_cpt=True,
                    checkmodel=False,
                    logger=logger,
                    sampling_fn=sampling_fn,
                    bif_loader_fn=bif_loader_fn,
                    dag2adjmat_fn=dag2adjmat_fn,
                    check_model_fn=check_model_fn,
                    print_cpd_fn=print_cpd_fn,
                )
                df = sampling_fn(model_dict, n=n)
            except Exception as e:
                if logger is not None:
                    logger.error(f'Error loading data: {e}')
                df = None
        elif name == 'garden':
            model_dict = fetch(
                name=name,
                as_dataframe=False,
                with_cpt=True,
                checkmodel=False,
                logger=logger,
                sampling_fn=sampling_fn,
                bif_loader_fn=bif_loader_fn,
                dag2adjmat_fn=dag2adjmat_fn,
                check_model_fn=check_model_fn,
                print_cpd_fn=print_cpd_fn,
            )
            df = sampling_fn(model_dict, n=n, seed=seed, noise=noise)
        elif name == 'house_property':
            model_dict = fetch(
                name=name,
                as_dataframe=False,
                with_cpt=True,
                checkmodel=False,
                logger=logger,
                sampling_fn=sampling_fn,
                bif_loader_fn=bif_loader_fn,
                dag2adjmat_fn=dag2adjmat_fn,
                check_model_fn=check_model_fn,
                print_cpd_fn=print_cpd_fn,
            )
            df = sampling_fn(model_dict, n=n, seed=seed, noise=noise)
        else:
            params = {'n_samples': n}
            df = dz.get(name, url=url, sep=sep, params=params)

        return df

    out = {}
    model = None
    if logger is not None:
        logger.info(f'Import <{name}>')

    if name == 'sprinkler':
        model = _example_sprinkler_model(with_cpt=with_cpt)
    elif name in ['asia', 'alarm', 'andes', 'sachs', 'water']:
        dataproperties = dz.get_dataproperties(name)
        path_to_data = dataproperties['curpath']
        bif_file = os.path.join(path_to_data, name + '.bif')

        if not os.path.isfile(bif_file):
            path_to_data = dz.download_from_url(dataproperties['filename'], url=dataproperties['url'])
            _ = dz.unzip(path_to_data)
            bif_file = os.path.join(path_to_data, name + '.bif')

        model = bif_loader_fn(bif_file)
    elif name == 'garden':
        model = _example_garden_model(with_cpt=with_cpt)
    elif name == 'house_property':
        model = _example_house_model(with_cpt=with_cpt)
    else:
        if os.path.isfile(name):
            model = bif_loader_fn(name)
        else:
            if logger is not None:
                logger.error(f'File or example does not exist: {name}')
            return out

    adjmat = dag2adjmat_fn(model)
    if name == 'house_property':
        adjmat = _example_house_property_adjmat_true().reindex(index=adjmat.index, columns=adjmat.columns).fillna(0.0)

    out['model'] = model
    out['adjmat'] = adjmat

    if model is not None and with_cpt and checkmodel and check_model_fn is not None:
        check_model_fn(out['model'])
        if logger is not None and logger.isEnabledFor(10) and print_cpd_fn is not None:
            print_cpd_fn(out)

    return out
