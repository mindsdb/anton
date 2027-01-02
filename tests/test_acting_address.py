"""Which addresses act on a plain GET (`acting_address`), read by the step's check, `web_fetch` and the browser."""

import pytest

from anton.core.utils.acting_address import address_acts


@pytest.mark.parametrize("url", [
    "https://shop.example.com/wp-admin/post.php?post=12&action=delete&_wpnonce=ab12",
    "https://shop.example.com/wp-admin/post.php?post=12&action=trash",
    "https://shop.example.com/cart?do=add_item&id=4",
    "https://shop.example.com/admin?op=deleteUser&id=4",
    "https://shop.example.com/items/5/remove?csrf_token=9f",
    "https://api.telegram.org/bot1:x/sendMessage?chat_id=1&text=hi",
    "https://ntfy.example.com/topic/publish?message=hi",
    "https://news.example.com/unsubscribe?u=1",
    "https://ci.example.com/job/deploy/build",
    "https://ci.example.com/job/a/job/b/buildWithParameters?ENV=prod",
    "https://hooks.zapier.com/hooks/catch/1/abc",
    "https://api.vercel.com/v1/integrations/deploy/prj_1/x",
    "https://n8n.example.com/webhook/abc",
    "https://dev.example.com/webhook/abc",
    "https://ci.example.com/job/docs/build",
    "https://api.example.com/createOrder",
    "https://example.com/api/addMember",
    "https://shop.example.com/orders/12/removeItem",
    "https://shop.example.com/setStatus?id=4&status=paid",
    "https://us-central1-shop.cloudfunctions.net/updatePrices",
    "https://shop.example.com/cron/updatePrices",
    "http://192.0.2.7/setRelay",
    "https://shop.example.com/cancelOrder",
    "https://shop.example.com/admin?task=run",
    "http://[bad",
    "https://shop.example.com/admin?op=DELETE&id=4",
    "https://shop.example.com/admin?action=Delete&id=4",
    "https://shop.example.com/orders/7/Delete",
    "https://api.telegram.org/bot1:x/sendmessage?chat_id=1&text=hi",
    "https://api.telegram.org/bot1:x/SendMessage?chat_id=1&text=hi",
    "https://api.telegram.org/bot1:x/setwebhook?url=https://hook.example",
    "https://api.telegram.org/bot1:x/deletewebhook",
    "https://api.telegram.org/bot1:x/sendmediagroup",
    "https://api.telegram.org/bot1:x/editmessagetext",
    "https://shop.example.com/admin?op=deleteuser&id=4",
])
def test_an_address_that_says_it_acts(url: str) -> None:
    assert address_acts(url)


@pytest.mark.parametrize("url", [
    "https://shop.example.com/admin?action=setup",
    "https://shop.example.com/admin?action=address",
    "https://shop.example.com/pinterest",
    "https://shop.example.com/postcard",
    "https://shop.example.com/setwebhook",
    "https://github.example.com/ada/shop/commits",
    "https://wiki.example.com/index.php?title=Home&action=edit",
    "https://wiki.example.com/index.php?title=Home&action=history",
    "https://shop.example.com/orders?token=9f&page=2",
    "https://shop.example.com/search?q=delete",
    "https://shop.example.com/settings",
    "https://shop.example.com/address/addresses",
    "https://docs.example.com/bots/sendMessage",
    "https://example.com/docs/api/sendMessage",
    "https://example.com/reference/publish",
    "https://shop.example.com/?tasks=delete",
    "https://shop.example.com/report?do=download",
    "https://shop.example.com",
    "https://redux-toolkit.js.org/api/createSlice",
    "https://redux.js.org/api/createStore",
    "https://example.github.io/client/api/deleteItem",
    "https://client.readthedocs.io/en/latest/sendMessage",
    "https://api.jquery.com/addClass/",
    "https://vueuse.org/shared/createSharedComposable",
    "https://docs.n8n.io/webhook/setup",
    "https://example.com/search?task=run+times",
])
def test_an_address_that_only_reads(url: str) -> None:
    assert not address_acts(url)


def test_a_documentation_page_still_acts_with_a_one_time_token() -> None:
    assert address_acts("https://docs.example.com/page?action=delete&_wpnonce=1")


def test_time_grows_with_the_address_not_faster() -> None:
    import time

    start = time.perf_counter()
    address_acts("https://a.example.com" + "/job/x" * 4000 + "/docs?" + "action=x&" * 4000)
    address_acts("https://" + "a-" * 4000 + "example.com" + "/x" * 4000 + "/addItem")
    assert time.perf_counter() - start < 1.0
