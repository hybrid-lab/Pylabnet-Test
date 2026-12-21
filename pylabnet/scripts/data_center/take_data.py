""" Module for taking data using arbitrary experiment scripts
    and Dataset objects """

import os
import sys
import copy
import shutil
import tempfile
import importlib
import uuid
import time
from datetime import datetime
import numpy as np
from PyQt5 import QtWidgets, QtGui, QtCore
from PyQt5.QtCore import Qt

from pylabnet.utils.logging.logger import LogHandler
from pylabnet.gui.pyqt.external_gui import Window
from pylabnet.utils.helper_methods import load_config, generic_save, unpack_launcher, save_metadata, load_script_config, find_client, get_ip, get_dated_subdirectory_filepath
from pylabnet.scripts.data_center import datasets
from pylabnet.scripts.data_center.sequence_viewer import ChannelInfo, SequenceRecorder, SequenceViewer
from pylabnet.scripts.data_center import simulation
from PyQt5.QtWidgets import QLabel, QLineEdit, QPushButton


REFRESH_RATE = 150   # refresh rate in ms, try increasing if GUI lags
PREVIEW_CHECK_MS = 100       # how often a preview looks whether its shot is over
PREVIEW_TIMEOUT_S = 180.0    # a preview still running after this long is stopped, with a warning
PREVIEW_GRACE_S = 10.0       # a script that has not stopped this long after being asked loses its simulated hardware
# A script can switch the sequence viewer off with a setting of this name in its INIT_DICT
# (0 = off: no recording, no window); scripts without it keep the viewer on
SEQUENCE_VIEWER_SETTING = 'sequence_viewer'
# A script can also switch it off for good, with no row to change, by setting this
# module-level name to False (e.g. a manual control panel, which plays no sequence)
SEQUENCE_VIEWER_FLAG = 'SEQUENCE_VIEWER'


class DataTaker:

    def __init__(self, logger=None, client_tuples=None, config=None, config_name=None):

        self.log = LogHandler(logger)
        self.dataset = None
        self.sequence_recorder = None
        self.sequence_viewer = None
        self.preview_state = None    # while a preview runs: its rig, temp folder and timing

        # Instantiate GUI window
        self.gui = Window(
            gui_template='data_taker',
            host=get_ip(),
            log=self.log,
        )

        # Configure list of experiments
        self.gui.config.setText(config_name)
        self.config = config
        self.exp_path = self.config['exp_path']
        if self.exp_path is None:
            self.exp_path = os.getcwd()
        sys.path.insert(1, self.exp_path)
        self.update_experiment_list()

        # Configure list of clients
        self.clients = {}

        # Configure list of missing clients
        self.missing_clients = {}

        # Keep track of valid init dict
        self.valid_init_dict = False

        # Setup Autosave
        # First check whether autosave is specified in config file
        if 'auto_save' in self.config:
            if self.config['auto_save']:
                self.gui.autosave.setChecked(True)

        # Retrieve Clients
        for client_entry in self.config['servers']:
            client_type = client_entry['type']
            client_config = client_entry['config']
            client = find_client(
                clients=client_tuples,
                settings=client_config,
                client_type=client_type,
                client_config=client_config,
                logger=self.log
            )

            if (client == None):
                self.missing_clients[simulation.client_name(client_entry)] = [client_type, client_config]
            else:
                self.clients[simulation.client_name(client_entry)] = client

        for client_name, client_obj in self.clients.items():
            client_item = QtWidgets.QListWidgetItem(client_name)
            client_item.setToolTip(str(client_obj))
            self.gui.clients.addItem(client_item)

        for client_name, client_config in self.missing_clients.items():
            client_item = QtWidgets.QListWidgetItem(client_name)
            client_item.setForeground(Qt.gray)
            self.gui.clients.addItem(client_item)
            self.log.error("Datataker missing client: " + client_name)

        # Configure button clicks
        self.gui.configure.clicked.connect(self.configure)
        self.gui.preview.clicked.connect(self.preview)
        self.gui.run.clicked.connect(self.run)
        self.gui.save.clicked.connect(self.save)
        self.gui.clearData.clicked.connect(self.clear_data)
        self.gui.load_config.clicked.connect(self.reload_config)
        # Keep the dataset's copy of the Notes tab current, so a script can save the notes
        # with its own data (dataset.notes), including notes typed while it runs
        self.gui.notes.textChanged.connect(self.sync_notes)
        self.gui.showMaximized()
        self.gui.apply_stylesheet()

    def update_experiment_list(self):
        """ Updates list of experiments """

        model = QtWidgets.QFileSystemModel()
        model.setRootPath(self.exp_path)
        model.setNameFilterDisables(False)
        model.setNameFilters(['*.py'])

        self.gui.exp.setModel(model)
        self.gui.exp.setRootIndex(model.index(self.exp_path))
        self.gui.exp.hideColumn(1)
        self.gui.exp.hideColumn(2)
        self.gui.exp.hideColumn(3)
        self.gui.exp.clicked.connect(self.display_experiment)

    def display_experiment(self, index):
        """ Displays the currently clicked experiment in the text browser

        :param index: index of (QTreeView) entry to display
        """

        filepath = self.gui.exp.model().filePath(index)

        if not os.path.isdir(filepath):
            with open(filepath, 'r') as exp_file:
                exp_content = exp_file.read()

            self.gui.exp_preview.setText(exp_content)
            self.gui.exp_preview.setStyleSheet('font: 10pt "Consolas"; '
                                               'color: rgb(255, 255, 255); '
                                               'background-color: rgb(0, 0, 0);')
            self.log.update_metadata(experiment_file=exp_content)

            self.cur_path = self.gui.exp.model().filePath(self.gui.exp.currentIndex())

            # build experiment name by turning path into module
            # for example: folder1/folder2/exp.py --> folder1.folder2.exp
            path_beyond_exp_path = self.cur_path.split('/')[len(self.exp_path.split(os.sep)):]
            # remove .py
            path_beyond_exp_path[-1] = path_beyond_exp_path[-1][:-3]

            self.exp_name = ''
            for module_path in path_beyond_exp_path:
                self.exp_name += module_path
                self.exp_name += '.'
            # remove final '.'
            self.exp_name = self.exp_name[:-1]

        self.load_init_dict(index)

    def load_init_dict(self, index):
        """ Displays the currently clicked experiment's init dict

        :param index: index of (QTreeView) entry to display
        """

        filepath = self.gui.exp.model().filePath(index)
        if not os.path.isdir(filepath):

            spec = importlib.util.spec_from_file_location("init_dict", filepath)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.valid_init_dict = True

            try:
                self.init_dict = mod.INIT_DICT
            except AttributeError:
                self.init_dict = {}
                self.valid_init_dict = False

        self.update_init_form()

    def create_gridlayout(self):

        input_init_scrollarea = self.gui.init_dict_scrollarea

        self.gui.scrollAreaWidgetContents = QtWidgets.QWidget()
        self.gui.input_dict_gridlayout = QtWidgets.QGridLayout(self.gui.scrollAreaWidgetContents)
        input_init_scrollarea.setWidget(self.gui.scrollAreaWidgetContents)

    def update_init_form(self):

        self.create_gridlayout()

        # Build input dict modification form
        input_grid_layout = self.gui.input_dict_gridlayout

        if not self.valid_init_dict:
            label = QLabel("No INIT_DICT found.")
            input_grid_layout.addWidget(label, 0, 0)
        else:

            try:
                for i, (variable_name, entry_dict) in enumerate(self.init_dict.items()):
                    for labelname, default_value in entry_dict.items():
                        label = QLabel(str(labelname))
                        value_entry = QLineEdit(str(default_value))
                        input_grid_layout.addWidget(label, i, 0)
                        input_grid_layout.addWidget(value_entry, i, 1)
            except AttributeError:
                label = QLabel("INIT_DICT found, but structure not valid.")
                input_grid_layout.addWidget(label, 0, 0)
                self.valid_init_dict = False

    def load_input_dict(self):
        """ Load input dict from Gridlayout in GUI"""

        if self.valid_init_dict:
            # load input dict
            input_grid_layout = self.gui.input_dict_gridlayout
            input_scrollarea = self.gui.scrollAreaWidgetContents

            num_cols = input_grid_layout.columnCount()
            num_rows = input_grid_layout.rowCount()
            init_widgets = input_scrollarea.children()[1:] # omitting first one since it's the gridlayout

            assert len(init_widgets) == num_cols * num_rows

            reconstructed_init_dict = {}

            for i in range(num_rows):
                reconstructed_init_dict[init_widgets[i * 2].text()] = float(init_widgets[i * 2 + 1].text())

            # reconstructed_init_dict is of form {"labelname" : "value"}
            # Now need to match it to the variable names:
            input_init_dict = self.init_dict # Is of form {"varname" : {"labelname" : "value"}}

            new_input_dict = self.init_dict.copy()

            for varname, entry_dict in new_input_dict.items():
                for labelname, _ in entry_dict.items():
                    new_input_dict[varname] = {labelname: reconstructed_init_dict[labelname]}

            # Commit input dict to parent dataset
            self.dataset.set_input_dict(new_input_dict)
        else:
            pass

    def busy(self, action):
        """ True, and logged, while an experiment or a preview runs: `action` must wait """
        try:
            running = self.experiment_thread.isRunning()
        except Exception:
            # No thread yet, or Qt has deleted the finished one
            running = False
        if running or self.preview_state is not None:
            self.log.warn(f'Did not {action}: the {"preview" if self.preview_state else "experiment"} '
                          f'is still in progress')
        return running or self.preview_state is not None

    def configure(self):
        """ Configures the currently selected experiment + dataset """

        self.log.info("THE EXPERIMENT IS CONFIURING")

        # If the experiment is running, do nothing
        if self.busy('configure experiment'):
            return

        # Until configure succeeds, Run is refused (it checks for a dataset)
        self.dataset = None

        # Load the config
        self.reload_config()

        if not self.set_up_experiment(self.config, self.clients):
            return

        self.log.info(f'Experiment {self.exp_name} configured')
        self.gui.exp_preview.setStyleSheet('font: 10pt "Consolas"; '
                                           'color: rgb(255, 255, 255); '
                                           'background-color: rgb(50, 50, 50);')

    def set_up_experiment(self, config, clients, channels=None, preview=False):
        """ What Configure and Preview share: loads the selected script, makes a fresh dataset
        on `config` with a sequence recorder over `clients`, and runs the script's configure()
        with `clients`. Returns True if all went well; on failure logs why, and
        self.dataset is None.

        :param channels: ChannelInfo for the recorder; None: from `config`
        :param preview: sets dataset.preview, so scripts can skip what only a real run does
        """

        if not hasattr(self, 'exp_name'):
            self.log.error('No experiment selected. Click a script in the Experiments list first.')
            return False

        if not self.valid_init_dict:
            self.log.warn("No valid INIT_DICT found.")

        # Load experiment module
        self.module = importlib.import_module(self.exp_name)
        self.module = importlib.reload(self.module)

        # Clear graph area and set up new or cleaned up dataset
        for index in reversed(range(self.gui.graph_layout.count())):
            try:
                self.gui.graph_layout.itemAt(index).widget().deleteLater()
            except AttributeError:
                try:
                    self.gui.graph_layout.itemAt(index).layout().deleteLater()
                except AttributeError:
                    pass
        self.gui.windows = {}
        # If we're not setting up a new measurement type, just clear the data

        # We are reading in the required base-dataset by looking at the define_dataset() as defined in the experiment script.
        try:
            classname = self.module.define_dataset()
        except AttributeError:
            error_msg = "No 'define_dataset' method found in experiment script."
            self.log.error("No 'define_dataset' method found in experiment script.")
            return False

        try:
            self.dataset = getattr(datasets, classname)(
                gui=self.gui,
                log=self.log,
                config=config
            )
        except AttributeError:
            error_msg = f"Dataset name {classname} as provided in 'define_dataset' method in experiment script is not valid."
            self.log.error(error_msg)
            return False
        self.dataset.preview = preview
        self.sync_notes()
        self.create_sequence_recorder(clients, channels)

        # Load input dict from GUI so it is accessible for config function.
        self.load_input_dict()

        # Run any pre-experiment configuration
        if hasattr(self.module, 'configure'):
            try:
                self.module.configure(dataset=self.dataset, **clients)
            except Exception as e:
                self.dataset = None
                self.log.error(f'Experiment {self.exp_name} configure failed, fix and press '
                               f'{"Preview" if preview else "Configure"} again: {type(e).__name__}: {e}')
                return False
        self.experiment = self.module.experiment
        return True

    def create_sequence_recorder(self, clients=None, channels=None):
        """ Sets up the sequence recorder (a fresh one per Configure, with the channels module
        reloaded) over `clients` (default: DataTaker's) and hands it to the dataset, so
        scripts can save it with their data """
        if self.sequence_recorder is not None:
            self.sequence_recorder.stop()
        try:
            self.sequence_recorder = SequenceRecorder(
                self.clients if clients is None else clients,
                channels=channels or ChannelInfo.from_config(self.config, self.log),
                log=self.log
            )
        except Exception as e:
            # The viewer is optional: a failure here must not stop the experiment
            self.sequence_recorder = None
            self.log.error(f'Sequence recorder not available: {type(e).__name__}: {e}')
        self.dataset.sequence_recorder = self.sequence_recorder

    def sequence_viewer_wanted(self):
        """ False if the script sets SEQUENCE_VIEWER = False, or its INIT_DICT has a
        SEQUENCE_VIEWER_SETTING row set to 0 """
        if getattr(getattr(self, 'module', None), SEQUENCE_VIEWER_FLAG, True) is False:
            return False
        inputs = getattr(self.dataset, '_input_dict', None) or {}
        if SEQUENCE_VIEWER_SETTING not in inputs:
            return True
        try:
            return float(self.dataset.get_input_parameter(SEQUENCE_VIEWER_SETTING)) != 0
        except Exception:
            return True

    def start_sequence_recorder(self):
        """ Starts recording and opens the viewer when any client supports it, unless the
        script's sequence viewer setting is 0 """
        recorder = self.sequence_recorder
        if recorder is None or not recorder.supported:
            return
        if not self.sequence_viewer_wanted():
            # Off for this run: nothing is polled, nothing is saved, and a viewer still open
            # from an earlier run is closed so it can't be mistaken for this one
            self.dataset.sequence_recorder = None
            if self.sequence_viewer is not None and self.sequence_viewer.isVisible():
                self.sequence_viewer.close()
            self.log.info('Sequence viewer off (the script\'s "Sequence viewer" setting is 0)')
            return
        self.dataset.sequence_recorder = recorder
        recorder.start()
        if self.sequence_viewer is None or not self.sequence_viewer.isVisible():
            # A new window keeps the plan of the one closed (spec section 9)
            plan = self.sequence_viewer.plan if self.sequence_viewer is not None else None
            self.sequence_viewer = SequenceViewer(recorder, plan=plan)
        else:
            # Still open from an earlier run: Configure may have made a new recorder since
            self.sequence_viewer.set_recorder(recorder)
        self.sequence_viewer.setWindowTitle('Sequence - preview' if self.preview_state else 'Sequence')
        self.sequence_viewer.show()

    def sync_notes(self):
        """ Copies the Notes tab text to dataset.notes. Runs in the GUI thread; scripts
        only read the attribute (a plain string, replaced whole), so no lock is needed """
        if self.dataset is not None:
            self.dataset.notes = self.gui.notes.toPlainText()

    def clear_data(self):
        """ Clears all data from curves"""
        if self.dataset is None:
            return
        self.log.info("Clearing data")
        self.dataset.clear_all_data()

    def run(self):
        """ Runs/stops the experiment """

        # Run experiment
        if self.gui.run.text() == 'Run':
            if self.preview_state is not None:
                self.log.error('A preview is running. Wait for it to end, press Configure, then Run.')
                return
            if self.dataset is None:
                self.log.error('Nothing configured. Select a script and press Configure (check the log for configure errors).')
                return
            self.gui.run.setStyleSheet('background-color: red')
            self.gui.run.setText('Stop')
            self.gui.preview.setEnabled(False)
            self.log.info('Experiment started')
            self.start_sequence_recorder()
            self.start_experiment(self.experiment, self.clients, finished=self.stop, saving=True)
            self.log.update_metadata(
                exp_start_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')    # local time, sortable
            )

        # Stop experiment
        else:
            # self.experiment_thread.running = False
            self.experiment_worker.running = False

    def start_experiment(self, experiment, clients, finished, saving):
        """ Runs `experiment` with `clients` on a thread of its own, the update thread
        redrawing the dataset meanwhile; calls `finished` when the thread has ended.
        Without `saving`, nothing autosaves. """

        # Run update thread
        self.update_thread = UpdateThread(
            autosave=saving and self.gui.autosave.isChecked(),
            save_time=self.gui.autosave_interval.value()
        )
        self.update_thread.data_updated.connect(self.dataset.update)
        if saving:
            self.update_thread.save_flag.connect(self.save)
            self.gui.autosave.toggled.connect(self.update_thread.update_autosave)
            self.gui.autosave_interval.valueChanged.connect(self.update_thread.update_autosave_interval)

        self.experiment_thread = QtCore.QThread()
        self.experiment_worker = ExperimentWorker(
            experiment,
            dataset=self.dataset,
            gui=self.gui,
            **clients
        )
        self.experiment_worker.moveToThread(self.experiment_thread)
        self.experiment_thread.started.connect(self.experiment_worker.run)
        self.experiment_worker.finished.connect(self.experiment_thread.quit)
        self.experiment_thread.finished.connect(finished)
        self.experiment_worker.finished.connect(self.experiment_worker.deleteLater)
        self.experiment_thread.finished.connect(self.experiment_thread.deleteLater)
        self.experiment_worker.status_flag.connect(self.dataset.interpret_status)

        self.experiment_thread.start()

    # -- Preview (SEQUENCE_VIEWER_SPEC.md, section 9)

    def preview(self):
        """ Runs the selected script for one shot on simulated hardware (simulation.SimRig),
        and shows it in the sequence viewer, which keeps it as the plan for the next runs.
        Saves nothing: the script's own saves go to a temp folder, deleted afterwards. The
        real clients are not used. Pressed while a preview runs, stops it. """

        if self.preview_state is not None:
            self.stop_preview()
            return
        if self.busy('preview'):
            return
        # A preview's dataset is not one to Run or Save
        self.dataset = None
        self.reload_config()
        if self.config is None:
            return
        channels = ChannelInfo.from_config(self.config, self.log)
        try:
            rig = simulation.SimRig(self.config['servers'], channels=channels, log=self.log)
        except Exception as e:
            self.log.error(f'Preview not possible: {type(e).__name__}: {e}')
            return
        folder = tempfile.mkdtemp(prefix='datataker_preview_')
        self.preview_state = {'rig': rig, 'folder': folder, 'started': time.time(), 'stop_asked': None}
        self.gui.run.setEnabled(False)
        self.gui.preview.setText('Stop preview')
        if self.sequence_viewer is not None:
            self.sequence_viewer.clear_plan()

        # The script saves where the config says: a copy of it, pointing at the temp folder
        config = copy.deepcopy(self.config)
        config['save_path'] = folder
        self.log.info(f'Preview of {getattr(self, "exp_name", "?")} on simulated hardware, one shot')
        if not self.set_up_experiment(config, rig.clients, channels, preview=True):
            self.end_preview()
            return
        self.start_sequence_recorder()
        self.start_experiment(self.preview_experiment, rig.clients, finished=self.end_preview, saving=False)
        self.preview_state['timer'] = timer = QtCore.QTimer()
        timer.timeout.connect(self.check_preview)
        timer.start(PREVIEW_CHECK_MS)

    def preview_experiment(self, **kwargs):
        """ The script's experiment() once (runs on the experiment thread): an error is logged
        and ends the preview, which never stops DataTaker """
        try:
            self.experiment(**kwargs)
        except Exception as e:
            self.log.error(f'Preview: {self.exp_name} failed: {type(e).__name__}: {e}')
        kwargs['thread'].running = False

    def check_preview(self):
        """ Ends the preview once its shot is over (GUI thread, on a timer): when the first
        shot has ended or a second has started, or after PREVIEW_TIMEOUT_S """
        state = self.preview_state
        if state is None or state['stop_asked'] is not None:
            if state is not None and time.time() - state['stop_asked'] > PREVIEW_GRACE_S:
                # The script ignores thread.running: take the hardware away, so its next call fails
                self.log.warn(f'Preview: the script has not stopped after {PREVIEW_GRACE_S:g} s; '
                              f'closing its simulated hardware')
                state['rig'].close()
                state['stop_asked'] = np.inf
            return
        shots = {}
        for shot in self.sequence_recorder.snapshot()['shots'] if self.sequence_recorder else []:
            shots.setdefault(shot['kind'], []).append(shot)
        shots.pop('free', None)
        done = any(len(kind) > 1 or not kind[0]['active'] for kind in shots.values())
        if not done and time.time() - state['started'] > PREVIEW_TIMEOUT_S:
            self.log.warn(f'Preview: no shot over after {PREVIEW_TIMEOUT_S:g} s; stopping it')
            done = True
        if done:
            self.stop_preview()

    def stop_preview(self):
        """ Asks the preview's script to stop (thread.running = False), as Stop does a run """
        state = self.preview_state
        if state is not None and state['stop_asked'] is None:
            state['stop_asked'] = time.time()
            self.experiment_worker.running = False

    def end_preview(self):
        """ After a preview: keeps its shot as the viewer's plan, closes the simulated
        hardware, deletes the temp folder, and leaves nothing to Run or Save """
        state, self.preview_state = self.preview_state, None
        if state is None:
            return
        if 'timer' in state:
            # The script ran: its shot is the plan
            state['timer'].stop()
            self.update_thread.running = False
            self.update_thread.wait()   # a QThread must not outlive its owner
            if self.sequence_recorder is not None:
                self.sequence_recorder.stop()
                if self.sequence_viewer is not None and self.sequence_viewer.recorder is self.sequence_recorder:
                    self.sequence_viewer.keep_plan()
        if self.dataset is not None:
            # Final redraw: the preview's display stays up until the next Configure
            self.dataset.update()
        state['rig'].close()
        shutil.rmtree(state['folder'], ignore_errors=True)
        self.dataset = None
        self.gui.run.setEnabled(True)
        self.gui.preview.setText('Preview')
        self.log.info('Preview done; press Configure, then Run')

    def stop(self):
        """ Stops the experiment"""

        self.gui.run.setStyleSheet('background-color: green')
        self.gui.run.setText('Run')
        self.gui.preview.setEnabled(True)
        self.log.info('Experiment stopped')
        self.update_thread.running = False
        if self.sequence_recorder is not None:
            self.sequence_recorder.stop()
        # Final redraw: a run shorter than REFRESH_RATE can end before the update thread fires
        self.dataset.update()

        self.log.update_metadata(
            exp_stop_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
        )

        # Autosave if relevant
        if self.gui.autosave.isChecked():
            self.save()

    def save(self):
        """ Saves data """

        if self.preview_state is not None:
            self.log.warn('A preview saves nothing.')
            return
        if self.dataset is None:
            self.log.error('Nothing to save: no experiment is configured.')
            return
        unique_id = str(uuid.uuid4())

        self.log.update_metadata(notes=self.gui.notes.toPlainText())
        filename = self.gui.save_name.text()
        directory = self.config['save_path']
        self.dataset.save(
            filename=filename,
            directory=directory,
            date_dir=True,
            unique_id=unique_id
        )
        save_metadata(self.log, filename, directory, True, unique_id)
        self.save_sequence(filename, directory, unique_id)
        self.log.info('Data saved')

    def save_sequence(self, filename, directory, unique_id):
        """ Saves the recorded sequence in a folder of its own next to this save's files """
        if self.sequence_recorder is None or getattr(self.dataset, 'sequence_recorder', None) is None:
            return    # no recorder, or the viewer was off for this run
        try:
            self.sequence_recorder.save(get_dated_subdirectory_filepath(directory, f'{filename}_{unique_id}'))
        except Exception as e:
            self.log.error(f'Sequence not saved: {type(e).__name__}: {e}')

    def reload_config(self):
        """ Loads a new config file """

        self.config = load_script_config(
            script='data_taker',
            config=self.gui.config.text(),
            logger=self.log
        )


class ExperimentThread(QtCore.QThread):
    """ Thread that simply runs the experiment repeatedly """

    # Flag to monitor whether experiment alarm goes off
    status_flag = QtCore.pyqtSignal(str)

    def __init__(self, experiment, **params):
        self.experiment = experiment
        self.params = params
        self.running = True
        super().__init__()
        self.start()

    def run(self):
        self.params['iter_num'] = 0
        while self.running:
            self.experiment(
                thread=self,
                status_flag=self.status_flag,
                **self.params)
            self.params['iter_num'] += 1


class ExperimentWorker(QtCore.QObject):
    """ Worker for Thread that simply runs the experiment repeatedly """

    # Flag to monitor whether experiment alarm goes off
    status_flag = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal()

    def __init__(self, experiment, **params):
        self.experiment = experiment
        self.params = params
        self.running = True
        super().__init__()
        # self.start()

    def run(self):
        self.params['iter_num'] = 0
        while self.running:
            self.experiment(
                thread=self,
                status_flag=self.status_flag,
                **self.params)
            self.params['iter_num'] += 1

        self.finished.emit()
        return


class UpdateThread(QtCore.QThread):
    """ Thread that continuously signals GUI to update data """

    data_updated = QtCore.pyqtSignal()
    save_flag = QtCore.pyqtSignal()

    def __init__(self, **kwargs):
        self.running = True
        self.autosave = kwargs['autosave']
        self.save_time = kwargs['save_time']
        super().__init__()
        self.start()

    def update_autosave(self, status: bool):
        """ Updates whether or not to autosave

        :param status: (bool) whether or not to autosave
        """

        self.autosave = status

    def update_autosave_interval(self, interval: int):
        """ Updates autosave interval

        :param interval: (int) duration in seconds for autosave
        """

        self.save_time = interval

    def run(self):
        last_save = time.time()
        while self.running:
            self.data_updated.emit()
            if self.autosave and np.abs(time.time() - last_save) > self.save_time:
                self.save_flag.emit()
                last_save = time.time()
            self.msleep(REFRESH_RATE)


def main():
    control = DataTaker(config='preselected_histogram')
    control.gui.app.exec_()


def launch(**kwargs):

    config = load_script_config(
        script='data_taker',
        config=kwargs['config'],
        logger=kwargs['logger']
    )

    # Instantiate Monitor script
    control = DataTaker(
        logger=kwargs['logger'],
        client_tuples=kwargs['clients'],
        config=config,
        config_name=kwargs['config']
    )
    control.gui.set_network_info(port=kwargs['server_port'])

    # Run continuously
    control.gui.app.exec_()


if __name__ == '__main__':
    main()
