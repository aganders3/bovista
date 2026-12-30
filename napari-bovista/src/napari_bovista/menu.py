"""What this adds to the View menu of napari's window."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app_model.types import Action, SubmenuItem, ToggleRule
from napari._app_model import get_app_model
from napari._app_model.constants import MenuGroup, MenuId
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication, QInputDialog

from napari_bovista.transparency import MAX_LAYERS, set_transparency, transparency_of

TRANSPARENCY_MENU = 'napari/view/bovista_transparency'
PEELED_LAYERS = (2, 4, 8, 16)


def add_menu() -> Callable[[], None] | None:
    """Returns what removes it, or None if napari has it already."""
    app = get_app_model()
    if any(action.id in app.commands for action in ACTIONS):
        return None
    submenu = SubmenuItem(submenu=TRANSPARENCY_MENU, title='Blend Translucent Layers', group=MenuGroup.RENDER)
    remove_actions = app.register_actions(ACTIONS)
    remove_submenu = app.menus.append_menu_items([(MenuId.MENUBAR_VIEW, submenu)])

    def remove() -> None:
        remove_submenu()
        remove_actions()

    return remove


# napari finds what to call these functions with by the types of their arguments.
def _choice(name: str, title: str, order: int, **setting: Any) -> Action:
    def choose(viewer: ViewerModel) -> None:
        set_transparency(viewer, **setting)

    def is_chosen(viewer: ViewerModel) -> bool:
        return transparency_of(viewer).describe() == setting

    return _action(name, title, order, choose, is_chosen)


def _action(name: str, title: str, order: int, callback: Callable, is_chosen: Callable) -> Action:
    return Action(
        id=f'napari-bovista.transparency.{name}',
        title=title,
        callback=callback,
        toggled=ToggleRule(get_current=is_chosen),
        menus=[{'id': TRANSPARENCY_MENU, 'order': order}],
        palette=False,  # the titles only make sense in the submenu
    )


def _ask_layers(viewer: ViewerModel) -> None:
    layers, accepted = QInputDialog.getInt(
        QApplication.activeWindow(), 'Blend Translucent Layers', 'Surfaces to sort at each pixel, from the nearest:',
        transparency_of(viewer).describe().get('layers', 4), 1, MAX_LAYERS,
    )
    if accepted:
        set_transparency(viewer, 'peeled', layers)


def _is_other_number(viewer: ViewerModel) -> bool:
    setting = transparency_of(viewer).describe()
    return setting['mode'] == 'peeled' and setting['layers'] not in PEELED_LAYERS


ACTIONS = [
    _choice('in_order', 'In Layer Order', 0, mode='in_order'),
    _choice('weighted', 'Weighted by Depth (Approximate)', 1, mode='weighted'),
    *(
        _choice(f'peeled_{layers}', f'Sorted, Nearest {layers} Surfaces', 1 + layers, mode='peeled', layers=layers)
        for layers in PEELED_LAYERS
    ),
    _action('peeled_other', 'Sorted, Other Number of Surfaces…', 100, _ask_layers, _is_other_number),
]
