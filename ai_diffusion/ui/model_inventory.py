from collections.abc import Awaitable, Callable
from pathlib import Path

from PyQt5.QtCore import QLocale, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import eventloop
from ..backend.client import ClientModels
from ..backend.comfy_client import ComfyClient
from ..backend.model_inventory import InstalledModel, delete_installed_model, installed_models
from ..backend.resources import Arch
from ..backend.server import Server, ServerState
from ..localization import translate as _
from ..model.root import root
from ..settings import ServerMode, settings

_item_role = Qt.ItemDataRole.UserRole


def _size(size: int):
    return QLocale().formattedDataSize(size)


class InstalledModelsTab(QWidget):
    changed = pyqtSignal()

    def __init__(self, server: Server, stop_server: Callable[[], Awaitable[None]], parent: QWidget):
        super().__init__(parent)
        self._server = server
        self._stop_server = stop_server
        self._deleting = False
        self._files: list[InstalledModel] = []
        self._scanned_path = server.path
        self._catalog: tuple[Path, ClientModels] | None = None
        self._total = QLabel(self)
        self._filter = QLineEdit(self)
        self._filter.setPlaceholderText(_("Filter architectures or files"))
        self._filter.textChanged.connect(self._filter_rows)
        refresh = QPushButton(_("Refresh"), self)
        refresh.clicked.connect(self.refresh)

        self._tree = QTreeWidget(self)
        self._tree.setHeaderLabels([_("Architecture / File"), _("Size"), _("Usage")])
        header = self._tree.header()
        assert header is not None
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._tree.itemSelectionChanged.connect(self.update_actions)

        self._delete_files = QPushButton(_("Delete selected files"), self)
        self._delete_files.clicked.connect(lambda: self._request_delete(False))
        self._delete_arch = QPushButton(_("Delete architecture files"), self)
        self._delete_arch.clicked.connect(lambda: self._request_delete(True))
        self._action_hint = QLabel(self)
        self._action_hint.setWordWrap(True)

        top = QHBoxLayout()
        top.addWidget(self._filter, 1)
        top.addWidget(refresh)
        actions = QHBoxLayout()
        actions.addWidget(self._action_hint, 1)
        actions.addWidget(self._delete_files)
        actions.addWidget(self._delete_arch)
        layout = QVBoxLayout(self)
        layout.addWidget(self._total)
        layout.addLayout(top)
        layout.addWidget(self._tree, 1)
        layout.addLayout(actions)
        self.update_actions()

    def refresh(self):
        self._scanned_path = self._server.path
        self._remember_catalog()
        catalog = self._catalog
        models = catalog[1] if catalog and catalog[0] == self._scanned_path else None
        self._files = installed_models(self._scanned_path, self._server.comfy_dir, models)
        self._tree.clear()
        self._total.setText(
            _("Installed model files: {size} ({count} files)").format(
                size=_size(sum(file.size for file in self._files)), count=len(self._files)
            )
        )
        groups: dict[Arch | None, list[InstalledModel]] = {}
        for file in self._files:
            for arch in sorted(file.architectures, key=lambda arch: arch.value) or [None]:
                groups.setdefault(arch, []).append(file)
        for arch, files in sorted(groups.items(), key=lambda entry: _group_name(entry[0])):
            size = sum(file.size for file in files)
            shared = sum(file.size for file in files if file.shared)
            row = QTreeWidgetItem([
                _group_name(arch),
                _size(size),
                _("{size} shared").format(size=_size(shared)),
            ])
            row.setData(0, _item_role, arch)
            self._tree.addTopLevelItem(row)
            for file in files:
                use = []
                if file.shared:
                    use.append(_("Shared"))
                if not file.managed:
                    use.append(_("External (read-only)"))
                child = QTreeWidgetItem(row, [file.name, _size(file.size), ", ".join(use)])
                child.setToolTip(0, str(file.path))
                child.setToolTip(2, ", ".join(_group_name(arch) for arch in file.architectures))
                child.setData(0, _item_role, file)
        self._filter_rows()
        self.update_actions()

    def _filter_rows(self):
        query = self._filter.text().strip().casefold()
        for index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(index)
            assert group is not None
            matches_group = query in group.text(0).casefold()
            visible = matches_group
            for child_index in range(group.childCount()):
                child = group.child(child_index)
                assert child is not None
                matches = matches_group or query in child.text(0).casefold()
                child.setHidden(not matches)
                visible |= matches
            group.setHidden(not visible)
            if query and visible:
                group.setExpanded(True)
        self.update_actions()

    def _selection(self, architecture: bool):
        picked = {
            row.data(0, _item_role) for row in self._tree.selectedItems() if not row.isHidden()
        }
        if architecture:
            return [
                file
                for file in self._files
                if file.managed and not file.shared and file.architectures.intersection(picked)
            ]
        return [file for file in self._files if file.managed and file in picked]

    def _can_delete(self):
        return self._scanned_path == self._server.path and self._server.state in {
            ServerState.not_installed,
            ServerState.missing_resources,
            ServerState.stopped,
            ServerState.update_required,
        }

    def update_actions(self):
        self._remember_catalog()
        files = bool(self._selection(False))
        architecture = bool(self._selection(True))
        can_request = self._can_request_delete()
        self._delete_files.setEnabled(can_request and files)
        self._delete_arch.setEnabled(can_request and architecture)
        if self._deleting:
            hint = _("Deleting model files…")
        elif self._scanned_path != self._server.path:
            hint = _("Refresh the list after changing the server path.")
        elif not can_request:
            hint = _("Wait for the current server operation to finish.")
        elif not files and not architecture:
            hint = _("Select a local file or an architecture with removable files.")
        elif self._server.state is ServerState.running:
            hint = _("Deletion will stop the local server after confirmation.")
        else:
            hint = _("Deleting by architecture keeps shared and external files.")
        self._action_hint.setText(hint)

    def _can_request_delete(self):
        return (
            not self._deleting
            and self._scanned_path == self._server.path
            and (self._can_delete() or self._server.state is ServerState.running)
        )

    def _remember_catalog(self):
        if settings.server_mode is ServerMode.managed and self._server.state is ServerState.running:
            if client := root.connection.client_if_connected:
                self._catalog = (self._server.path, client.models)

    def _request_delete(self, architecture: bool):
        eventloop.run(self._delete(architecture))

    async def _delete(self, architecture: bool):
        files = self._selection(architecture)
        if not files or not self._can_request_delete():
            return
        message = _("Permanently delete {count} model files ({size})?").format(
            count=len(files), size=_size(sum(file.size for file in files))
        )
        if any(file.shared for file in files):
            message += "\n\n" + _("Shared files may be required by other models.")
        stop = self._server.state is ServerState.running
        if stop:
            message += "\n\n" + _(
                "The local server will be stopped and can be started again manually."
            )
        dialog = QMessageBox(QMessageBox.Icon.Warning, _("Delete models"), message, parent=self)
        dialog.setDetailedText("\n".join(str(file.path) for file in files))
        delete = dialog.addButton(
            _("Stop and delete") if stop else _("Delete"), QMessageBox.ButtonRole.DestructiveRole
        )
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        confirmed_path = self._scanned_path
        dialog.exec_()
        if (
            dialog.clickedButton() != delete
            or confirmed_path != self._scanned_path
            or not self._can_request_delete()
        ):
            return
        self._deleting = True
        self.update_actions()
        try:
            if stop and self._server.state is ServerState.running:
                client = root.connection.client_if_connected
                if isinstance(client, ComfyClient) and (client.is_executing or client.queued_count):
                    QMessageBox.information(
                        self,
                        _("Delete models"),
                        _("Wait for queued generations to finish before deleting."),
                    )
                    return
                await self._stop_server()
            if confirmed_path == self._scanned_path and self._can_delete():
                self._delete_files_from_disk(files)
        finally:
            self._deleting = False
            self.update_actions()

    def _delete_files_from_disk(self, files: list[InstalledModel]):
        errors: list[str] = []
        for file in files:
            try:
                delete_installed_model(file, self._scanned_path)
            except OSError as error:
                errors.append(f"{file.name}: {error}")
        self.changed.emit()
        self.refresh()
        if errors:
            QMessageBox.warning(self, _("Some files could not be deleted"), "\n".join(errors))


def _group_name(arch: Arch | None):
    if arch is Arch.all:
        return _("Shared components")
    return arch.value if arch else _("Unclassified files")
