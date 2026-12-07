"""給使用者看的例外：訊息本身就是繁體中文白話，可以直接顯示在介面上。

其他例外（torch、numpy、transformers…）的訊息是英文技術細節，介面不直接顯示。
"""


class UserFacingError(Exception):
    """訊息可直接顯示給使用者的錯誤。"""


class InvalidInputError(UserFacingError, ValueError):
    """使用者輸入或設定檔內容不正確。"""


class ProcessingError(UserFacingError, RuntimeError):
    """處理過程失敗（工具未安裝、轉檔失敗等），訊息已說明該怎麼做。"""
