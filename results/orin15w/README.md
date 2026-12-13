# Orin 15 W 板测回传

每批结果放在 `results/orin15w/<批次名>/`。提交 `.tar.gz` 原包和配套的 `.tar.gz.sha256`，保留验收、正式测试和失败日志。打包时排除 TensorRT `.plan` 文件。仓库与 PR 公开，请先确认包内日志可以公开。 [回传文件清单和打包命令](../../deploy/jetson/README.md#6-回传结果)

## 提交结果

接受 GitHub 协作者邀请后，在 `GZRrui/tasco-orin-bench` 的本地仓库根目录打开 Bash。准备好已有的 `.tar.gz` 和同目录下的 `.tar.gz.sha256`。运行下面的命令，提示时输入压缩包路径。脚本先核对原包，再从 `main` 创建独立分支，并为提交目录写入可直接校验的相对路径清单。

```bash
(
  set -eu
  printf '%s' '请输入 .tar.gz 原包路径: '
  IFS= read -r package
  if [ ! -f "$package" ] || [ ! -f "$package.sha256" ]; then
    printf '%s\n' '找不到原包或同名 .sha256 文件。' >&2
    exit 1
  fi
  read -r expected _ < "$package.sha256"
  actual=$(sha256sum < "$package")
  if [ "${actual%% *}" != "$expected" ]; then
    printf '%s\n' '原包的 SHA-256 与清单不一致。' >&2
    exit 1
  fi

  archive=${package##*/}
  batch=${archive%.tar.gz}
  branch="results/orin15w-$(date +%Y%m%d-%H%M%S)"
  dest="results/orin15w/$batch"
  git fetch origin main
  git switch -c "$branch" origin/main
  mkdir -p -- "$dest"
  cp -- "$package" "$dest/$archive"
  printf '%s  %s\n' "$expected" "$archive" > "$dest/$archive.sha256"
  (cd "$dest" && sha256sum -c -- "$archive.sha256")
  git add -- "$dest/$archive" "$dest/$archive.sha256"
  git commit -m "Add Orin 15 W benchmark results for $batch" -- \
    "$dest/$archive" "$dest/$archive.sha256"
  git push -u origin "$branch"
)
```

推送完成后，在 GitHub 用该分支向 `main` 开 PR。正文请写明板卡型号、实际功耗模式、已跑模型、散热设置和运行异常。把 PR 链接发给对接人，保留板端原包供复核。 [创建 PR](https://github.com/GZRrui/tasco-orin-bench/compare)
