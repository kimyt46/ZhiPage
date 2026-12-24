"""按用户存放上传文件的 MD5 记录（每行一条 JSON），用于上传去重与按文件名删除。"""
import json
import os
from datetime import datetime

import aiofiles

from app.utils.config import chroma_config
from app.utils.path_tool import get_abstract_path

MD5_FILENAME = "md5_hex_store.txt"


class MD5Store:
    def __init__(self):
        self.base_dir = os.path.dirname(get_abstract_path(chroma_config["md5_hex_store"]))

    def _md5_path(self, user_id: str = None) -> str:
        """用户目录 data/md5_hex_store/user_md5/{user_id}/，未传 user_id 用 public_md5。"""
        sub = os.path.join("user_md5", user_id) if user_id else "public_md5"
        return os.path.join(self.base_dir, sub, MD5_FILENAME)

    async def _read_records(self, user_id: str = None) -> list[dict]:
        path = self._md5_path(user_id)
        if not os.path.exists(path):
            return []
        records = []
        async with aiofiles.open(path, "r", encoding="utf-8") as f:
            async for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    records.append({"md5": line, "filename": None, "original_filename": None, "upload_time": None})
        return records

    async def _write_records(self, path: str, records: list[dict]) -> None:
        if not records:
            if os.path.exists(path):
                os.remove(path)
            folder = os.path.dirname(path)
            if os.path.isdir(folder):
                try:
                    os.rmdir(folder)
                except OSError:
                    pass
            return
        async with aiofiles.open(path, "w", encoding="utf-8") as f:
            for record in records:
                await f.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def check_md5_hex(self, md5: str, user_id: str = None) -> bool:
        return any(record.get("md5") == md5 for record in await self._read_records(user_id))

    async def save_md5_hex(self, md5: str, filename: str = None, original_filename: str = None,
                           user_id: str = None) -> None:
        path = self._md5_path(user_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        record = {
            "md5": md5,
            "filename": filename,
            "original_filename": original_filename,
            "upload_time": datetime.now().isoformat(),
        }
        async with aiofiles.open(path, "a", encoding="utf-8") as f:
            await f.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def delete_user_md5(self, user_id: str) -> None:
        path = self._md5_path(user_id)
        if os.path.exists(path):
            os.remove(path)
        folder = os.path.dirname(path)
        if os.path.isdir(folder):
            try:
                os.rmdir(folder)
            except OSError:
                pass

    async def delete_by_filename(self, user_id: str, filename: str):
        """删除匹配文件名的记录，返回被删记录的 md5；未找到返回 None。"""
        path = self._md5_path(user_id)
        remaining, found_md5 = [], None
        for record in await self._read_records(user_id):
            name = record.get("filename") or record.get("original_filename")
            if name == filename:
                found_md5 = record.get("md5")
            else:
                remaining.append(record)
        if found_md5 is None:
            return None
        await self._write_records(path, remaining)
        return found_md5
