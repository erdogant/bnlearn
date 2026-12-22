"""Write a discrete Bayesian network to a file that other programs can read."""
# ------------------------------------
# Name        : export.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import logging
import os
import re

from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.readwrite import BIFWriter, NETWriter

from bnlearn.utils import model_kind

logger = logging.getLogger("bnlearn")


def export_model(model, filepath, overwrite=False):
    """Write a discrete network with its probability tables to a BIF or NET file.

    Description
    -----------
    BIF and NET are text formats to exchange Bayesian networks with other programs. BIF can be read by the R package
    bnlearn, and NET by Hugin and GeNIe, among others. Use bn.save() to store a model for use in Python.

    Names of variables and states may contain characters that have a meaning in these formats, such as spaces, commas and
    brackets. These are replaced by an underscore, with a warning. For example, the state (1.5, 3.0] becomes 1.5_3.0.

    Parameters
    ----------
    model : dict
        Discrete model with probability tables, such as the output of bn.parameter_learning.fit().
    filepath : str
        File to write. The extension sets the format: '.bif' or '.net'.
    overwrite : bool, (default: False)
        Overwrite the file if it exists.

    Returns
    -------
    str
        Path of the file.

    Examples
    --------
    >>> import bnlearn as bn
    >>> model = bn.fetch('sprinkler')
    >>> bn.export_model(model, 'sprinkler.bif')
    >>> bn.export_model(model, 'sprinkler.net')

    """
    filepath = str(filepath)
    extension = os.path.splitext(filepath)[1].lower()
    if extension not in ('.bif', '.net'):
        raise ValueError('[bnlearn] >The file name must end with .bif or .net. Got: %s' % (filepath))
    dag = model.get('model') if isinstance(model, dict) else model
    if model_kind(model) != 'discrete' or not isinstance(dag, DiscreteBayesianNetwork) or len(dag.get_cpds()) == 0:
        raise ValueError('[bnlearn] >Only discrete networks with probability tables can be written to a BIF or NET file. '
                         'Learn the tables first with bn.parameter_learning.fit(), or use bn.save() for continuous and mixed models.')
    if os.path.isfile(filepath) and not overwrite:
        raise FileExistsError('[bnlearn] >File already exists: %s. Use overwrite=True to replace it.' % (filepath))
    dag.check_model()

    writer = BIFWriter if extension == '.bif' else _NETWriter
    writer(_with_valid_names(dag, extension)).write(filepath)
    logger.info('Network is written to [%s].' % (filepath))
    return filepath


class _NETWriter(NETWriter):
    """The writer of pgmpy rounds the probabilities to 8 decimals. Write all decimals instead."""

    def net_cpd(self, var_name):
        def nested(values):
            if values.ndim == 0: return repr(float(values))
            return '(' + ' '.join(nested(v) for v in values) + ')'

        cpd = self.model.get_cpds(var_name)
        # Order in the file: the first parent changes slowest, the variable itself fastest.
        return nested(cpd.values.transpose(*range(1, cpd.values.ndim), 0))


def _with_valid_names(dag, extension):
    """Copy of the network in which the names of the variables and states are valid in the file."""
    nodes = _valid_names(dag.nodes(), 'variables', identifier=extension == '.net')
    states = {node: _valid_names(dag.get_cpds(node).state_names[node], 'states of [%s]' % (node)) for node in dag.nodes()}

    out = DiscreteBayesianNetwork()
    out.add_nodes_from(nodes.values())
    out.add_edges_from((nodes[i], nodes[j]) for i, j in dag.edges())
    if dag.name: out.name = re.sub(r'\W', '_', str(dag.name))
    for cpd in dag.get_cpds():
        parents = cpd.variables[1:]
        out.add_cpds(TabularCPD(nodes[cpd.variable], cpd.variable_card, cpd.get_values(),
                                evidence=[nodes[p] for p in parents], evidence_card=[len(states[p]) for p in parents],
                                state_names={nodes[v]: [states[v][s] for s in cpd.state_names[v]] for v in cpd.variables}))
    return out


def _valid_names(names, label, identifier=False):
    """Dictionary with the name in the file for each name. An identifier has only letters, digits and underscores."""
    out = {}
    for name in names:
        valid = str(name)
        if identifier:
            valid = re.sub(r'\W', '_', valid)
            if not re.match(r'[^\W\d_]', valid): valid = 'X' + valid
        elif re.search(r'[\s,;|"(){}\[\]]|//|/\*', valid):
            valid = re.sub(r'[\s,;|"(){}\[\]]+|//|/\*', '_', valid).strip('_')
        out[name] = valid

    changed = {str(name): valid for name, valid in out.items() if str(name) != valid}
    if '' in out.values() or len(set(out.values())) < len(out):
        raise ValueError('[bnlearn] >The names of the %s are not unique after removing the characters that are not allowed: %s. Rename these first.' % (label, changed))
    if changed:
        logger.warning('The %s have names that are not allowed in the file. Renamed: %s' % (label, changed))
    return out
