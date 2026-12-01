#![cfg(target_os = "macos")]

use objc2::rc::Retained;
use objc2::{define_class, msg_send, sel, MainThreadOnly};
use objc2_app_kit::{NSApplication, NSEventModifierFlags, NSMenu, NSMenuItem};
use objc2_foundation::{MainThreadMarker, NSObject, NSObjectProtocol, NSString};
use std::cell::RefCell;
use std::sync::atomic::{AtomicI8, Ordering};

const ACTION_NONE: i8 = 0;
const ACTION_ZOOM_IN: i8 = 1;
const ACTION_ZOOM_OUT: i8 = 2;
const ACTION_ZOOM_RESET: i8 = 3;

static MENU_ACTION: AtomicI8 = AtomicI8::new(ACTION_NONE);

thread_local! {
    static MENU_TARGET: RefCell<Option<Retained<MenuActions>>> = const { RefCell::new(None) };
}

define_class! {
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    struct MenuActions;

    unsafe impl NSObjectProtocol for MenuActions {}

    impl MenuActions {
        #[unsafe(method(zoomIn:))]
        fn zoom_in(&self, _sender: Option<&NSMenuItem>) {
            MENU_ACTION.store(ACTION_ZOOM_IN, Ordering::Relaxed);
        }

        #[unsafe(method(zoomOut:))]
        fn zoom_out(&self, _sender: Option<&NSMenuItem>) {
            MENU_ACTION.store(ACTION_ZOOM_OUT, Ordering::Relaxed);
        }

        #[unsafe(method(zoomReset:))]
        fn zoom_reset(&self, _sender: Option<&NSMenuItem>) {
            MENU_ACTION.store(ACTION_ZOOM_RESET, Ordering::Relaxed);
        }
    }
}

impl MenuActions {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: MenuActions inherits NSObject and uses its designated init.
        unsafe { msg_send![super(this), init] }
    }
}

fn item(
    title: &str,
    key: &str,
    action: Option<objc2::runtime::Sel>,
    mtm: MainThreadMarker,
) -> Retained<NSMenuItem> {
    // SAFETY: selectors are declared by AppKit or MenuActions above.
    unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            &NSString::from_str(title),
            action,
            &NSString::from_str(key),
        )
    }
}

fn submenu(title: &str, mtm: MainThreadMarker) -> Retained<NSMenu> {
    NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str(title))
}

pub fn install() {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };

    let main = submenu("Zigma", mtm);
    let target = MenuActions::new(mtm);
    MENU_TARGET.with(|slot| *slot.borrow_mut() = Some(target.clone()));

    let app_menu = submenu("Zigma", mtm);
    let about = item(
        "About Zigma",
        "",
        Some(sel!(orderFrontStandardAboutPanel:)),
        mtm,
    );
    let hide = item("Hide Zigma", "h", Some(sel!(hide:)), mtm);
    let hide_others = item("Hide Others", "h", Some(sel!(hideOtherApplications:)), mtm);
    let show_all = item("Show All", "", Some(sel!(unhideAllApplications:)), mtm);
    let quit = item("Quit Zigma", "q", Some(sel!(terminate:)), mtm);
    app_menu.addItem(&about);
    app_menu.addItem(&NSMenuItem::separatorItem(mtm));
    app_menu.addItem(&hide);
    app_menu.addItem(&hide_others);
    app_menu.addItem(&show_all);
    app_menu.addItem(&NSMenuItem::separatorItem(mtm));
    app_menu.addItem(&quit);
    let app_item = item("Zigma", "", None, mtm);
    // NSMenuItem retains its submenu; the main menu retains the item.
    app_item.setSubmenu(Some(&app_menu));
    main.addItem(&app_item);

    let view_menu = submenu("View", mtm);
    let zoom_in = item("Zoom In", "+", Some(sel!(zoomIn:)), mtm);
    let zoom_out = item("Zoom Out", "-", Some(sel!(zoomOut:)), mtm);
    let zoom_reset = item("Reset Zoom", "0", Some(sel!(zoomReset:)), mtm);
    for zoom_item in [&zoom_in, &zoom_out, &zoom_reset] {
        // SAFETY: target is the retained MenuActions instance held for this thread.
        unsafe {
            zoom_item.setTarget(Some(&*target));
        }
        zoom_item.setKeyEquivalentModifierMask(NSEventModifierFlags::Command);
    }
    view_menu.addItem(&zoom_in);
    view_menu.addItem(&zoom_out);
    view_menu.addItem(&zoom_reset);
    view_menu.addItem(&NSMenuItem::separatorItem(mtm));
    let fullscreen = item(
        "Toggle Full Screen",
        "f",
        Some(sel!(toggleFullScreen:)),
        mtm,
    );
    view_menu.addItem(&fullscreen);
    let view_item = item("View", "", None, mtm);
    view_item.setSubmenu(Some(&view_menu));
    main.addItem(&view_item);

    let help_menu = submenu("Help", mtm);
    let help = item("Zigma Help", "", None, mtm);
    help_menu.addItem(&help);
    let help_item = item("Help", "", None, mtm);
    help_item.setSubmenu(Some(&help_menu));
    main.addItem(&help_item);

    let app = NSApplication::sharedApplication(mtm);
    app.setMainMenu(Some(&main));
}

pub fn take_action() -> Option<i8> {
    let action = MENU_ACTION.swap(ACTION_NONE, Ordering::Relaxed);
    match action {
        ACTION_ZOOM_IN | ACTION_ZOOM_OUT | ACTION_ZOOM_RESET => Some(action),
        _ => None,
    }
}
