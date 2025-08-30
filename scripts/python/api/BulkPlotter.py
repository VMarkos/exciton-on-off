# api/BulkPlotter.py

import json

from matplotlib import pyplot as plt

class BulkPlotter:
    def __init__(self, bulk_path: str) -> None:
        with open(bulk_path, 'r') as file:
            self.bulk_res = json.load(file)
        self._id: str = os.path.basename(bulk_path)[:-5]
        self.fig = None
        # Globals
        self.CWD = os.path.abspath(os.path.dirname(__file__))
        self.PLOTS_DIR = os.path.join(self.CWD, '..', 'plots')
        # TODO: You are here, trying to implement a generic bulk plotting function
    
    def plot(self, filename: str='') -> None:
        if filename == '':
            filename = f'bulk_plot'
        self.fig, self.ax = plt.subplots()
