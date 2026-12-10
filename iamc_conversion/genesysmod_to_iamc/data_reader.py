import gdxpds
import yaml
import os
import pandas as pd
import genesysmod_to_iamc.data_wrapper as dw
import logging
from genesysmod_to_iamc._statics import *
from collections import OrderedDict


def loadmap_from_csv(file):
    """A mapping file (mappings/<file>.csv, two columns without header) as a dict: GENeSYS-MOD name -> IAMC name.
    Every name may appear once. Rows whose first column starts with # are switched off (they never match a
    GENeSYS-MOD name); a name technology:mode applies to that operating mode only (see _select in
    data_transform.py)."""
    filename = file + ".csv"
    table = pd.read_csv(DEF_MAPPINGS_PATH / filename, header=None, index_col=0)
    names = table.index.astype(str)
    twice = sorted(set(names[names.duplicated() & ~names.str.startswith('#')]))
    if twice:
        raise ValueError(f'mappings/{filename} lists {", ".join(twice)} more than once; a name can have one '
                         f'variable only')
    return table.squeeze("columns").to_dict()

def loaddf_from_csv(file):
    filename = file + ".csv"
    return pd.read_csv(DEF_MAPPINGS_PATH / filename, header=0)

def load_aggregations():
    """The sums of mappings/aggregations.yaml, in the order in which they are added."""
    with open(DEF_MAPPINGS_PATH / 'aggregations.yaml', encoding='utf-8') as stream:
        return yaml.safe_load(stream)['steps']

def loadmap_iso2_countries():
    with open(Path(__file__).parent / 'mappings' / 'GENeSYS-MOD 4.0.yaml', 'r') as stream:
        country_codelist = yaml.load(stream, Loader=yaml.FullLoader)

        native_list = country_codelist['native_regions']

        iso2_mapping = {k: v for d in native_list for k, v in d.items()}

    return iso2_mapping


def load_gdx_file(input_file, gams_dir):
    file_name = input_file + ".gdx"
    logging.info('Loading gdx with output results')
    output_gdx = gdxpds.to_dataframes(settings.input_path / file_name, gams_dir=gams_dir,
                                      symbols=list(DEF_CSV_TABLES.values()))

    return dw.DataWrapper(input_file, output_gdx)

def load_csv_file(input_file):
    """Read the result csv files of the Julia version whose names contain input_file (see DEF_CSV_TABLES)."""
    logging.info('Loading CSVs with output results')
    output_csvs = OrderedDict()

    for filename in os.listdir(settings.input_path):
        if input_file not in filename or not filename.endswith('.csv'):
            continue
        for table, sheet in DEF_CSV_TABLES.items():
            # the underscore keeps other tables out, e.g. output_emissions_* (emission intensities)
            if filename.startswith(table + '_'):
                if sheet in output_csvs:
                    raise ValueError(f'Several {table} files contain "{input_file}" in {settings.input_path}')
                # all columns as text, as in the gdx (e.g. modes are compared with '1'), only values as numbers
                df = pd.read_csv(os.path.join(settings.input_path, filename), dtype=str, keep_default_na=False)
                if table == 'output_technology_costs_detailed':
                    df = _repair_swapped_year_fuel(df)
                output_csvs[sheet] = df.astype({'Value': float})

    missing = [table for table, sheet in DEF_CSV_TABLES.items() if sheet not in output_csvs]
    if missing:
        raise FileNotFoundError(f'No {", ".join(missing)} files containing "{input_file}" in {settings.input_path}')
    return dw.DataWrapper(input_file, output_csvs)


def _repair_swapped_year_fuel(df):
    """The Julia version writes the levelized costs of storages with Fuel and Year swapped (genesysmod_results.jl:
    lc_tot_st is indexed region, technology, year, fuel but written with dim_names Region, Technology, Fuel, Year).
    Swap them back, so that the rows read like all others."""
    swapped = ~df['Year'].str.fullmatch(r'\d{4}') & df['Fuel'].str.fullmatch(r'\d{4}')
    if swapped.any():
        logging.warning(f'{swapped.sum()} rows of output_technology_costs_detailed had Fuel and Year swapped '
                        f'(storage levelized costs of the Julia version); swapped back')
        df.loc[swapped, ['Fuel', 'Year']] = df.loc[swapped, ['Year', 'Fuel']].values
    return df
