//! Drawing the app: the frame and the sheets over it.

#[allow(unused_imports)]
use super::*;

impl Render for LucemApp {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = self.store.read(cx);
        let notifications_open = s.notifications_open;
        let notifications = s.notifications.clone();
        let active_toast = s.active_toast.clone();
        let st_close = self.store.clone();
        let st_clear = self.store.clone();
        let st_dismiss = self.store.clone();
        let st_open = self.store.clone();

        div()
            .id("lucem-app")
            .relative()
            .size_full()
            .on_action(cx.listener(|this, _: &ToggleSidebar, _, cx| {
                this.store.update(cx, |s, cx| s.request_view(ViewRequest::ToggleSides, cx))
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                if let Some(p) = paths.paths().first().cloned() {
                    this.open_path(p, cx);
                }
            }))
            .child(self.shell.clone())
            // Floating Before <-> After animated hover preview card for any hovered op
            .child(self.op_hover_preview.clone())
            // A running job shows in the status bar (with Cancel) and where it was started (Find
            // cells: its panel); no floating card on top of them (12-09)
            // Notification popover anchored above the bottom-bar Bell icon
            .when(notifications_open, |d| {
                d.child(
                    v_flex()
                        .id("notifications-popover")
                        .occlude()
                        .absolute()
                        .bottom(px(36.))
                        .right(px(12.))
                        .w(px(360.))
                        .max_h(px(340.))
                        .rounded(px(theme::RADIUS_LG))
                        .border_1()
                        .border_color(color::border())
                        .bg(color::raised())
                        .p(px(theme::MD))
                        .gap(px(theme::SM))
                        .child(
                            h_flex()
                                .items_center()
                                .gap(px(theme::XS))
                                .child(Icon::new(IconName::Bell).small().text_color(color::text_muted()))
                                .child(
                                    div()
                                        .flex_1()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(color::text())
                                        .child("Notifications"),
                                )
                                .when(!notifications.is_empty(), |h| {
                                    h.child(Button::new("notif-clear").ghost().xsmall().label("Clear").on_click(
                                        move |_, _, cx| st_clear.update(cx, |s, cx| s.clear_notifications(cx)),
                                    ))
                                })
                                .child(
                                    Button::new("notif-close")
                                        .ghost()
                                        .xsmall()
                                        .icon(Icon::new(IconName::Close))
                                        .on_click(move |_, _, cx| {
                                            st_close.update(cx, |s, cx| s.toggle_notifications(cx))
                                        }),
                                ),
                        )
                        .child(
                            v_flex()
                                .id("notifications-list")
                                .flex_1()
                                .min_h_0()
                                .max_h(px(260.))
                                .overflow_y_scroll()
                                .gap(px(theme::XS))
                                .when(notifications.is_empty(), |v| {
                                    v.child(
                                        div()
                                            .py(px(theme::MD))
                                            .text_xs()
                                            .text_color(color::text_muted())
                                            .child("No notifications yet."),
                                    )
                                })
                                .children(notifications.iter().rev().map(|n| {
                                    h_flex()
                                        .gap(px(theme::SM))
                                        .p(px(theme::SM))
                                        .rounded(px(theme::RADIUS_SM))
                                        .bg(color::panel())
                                        .items_start()
                                        .child(
                                            div()
                                                .mt(px(5.))
                                                .size(px(6.))
                                                .rounded(px(3.))
                                                .flex_none()
                                                .bg(if n.is_error { color::danger() } else { color::accent_mark() }),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_w_0()
                                                .text_xs()
                                                .text_color(color::text())
                                                .child(n.message.clone()),
                                        )
                                })),
                        ),
                )
            })
            // Auto-dismissing toast anchored above the bottom-bar Bell icon
            .when(!notifications_open && active_toast.is_some(), |d| {
                let toast = active_toast.unwrap();
                let toast_id = toast.id;
                let stripe = if toast.is_error { color::danger() } else { color::accent_mark() };
                d.child(
                    h_flex()
                        .id("status-toast")
                        .occlude()
                        .absolute()
                        .bottom(px(36.))
                        .right(px(12.))
                        .max_w(px(400.))
                        .rounded(px(theme::RADIUS_LG))
                        .border_1()
                        .border_color(color::border())
                        .bg(color::raised())
                        .overflow_hidden()
                        .items_center()
                        .child(div().w(px(3.)).h_full().flex_none().bg(stripe))
                        .child(
                            h_flex()
                                .flex_1()
                                .min_w_0()
                                .px(px(theme::MD))
                                .py(px(theme::SM))
                                .gap(px(theme::SM))
                                .items_center()
                                .child(Icon::new(IconName::Bell).small().text_color(stripe))
                                .child(
                                    div()
                                        .id("toast-body")
                                        .flex_1()
                                        .min_w_0()
                                        .cursor_pointer()
                                        .text_xs()
                                        .text_color(color::text())
                                        .on_click(move |_, _, cx| {
                                            st_open.update(cx, |s, cx| s.toggle_notifications(cx))
                                        })
                                        .child(toast.message),
                                )
                                .child(
                                    Button::new("toast-dismiss")
                                        .ghost()
                                        .xsmall()
                                        .icon(Icon::new(IconName::Close))
                                        .tooltip("Dismiss")
                                        .on_click(move |_, _, cx| {
                                            st_dismiss.update(cx, |s, cx| s.dismiss_toast(Some(toast_id), cx))
                                        }),
                                ),
                        ),
                )
            })
    }
}
