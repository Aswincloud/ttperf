#!/bin/bash
# Update PyPI package script
#
# Stops at the first failing step: a failed build must never be followed by an
# upload of whatever an earlier build left in dist/.
set -euo pipefail

echo "🔄 Updating ttperf package..."

# Check if version argument provided
if [ $# -eq 0 ]; then
    echo "Usage: ./update_pypi.sh <new_version>"
    echo "Example: ./update_pypi.sh 0.1.1"
    exit 1
fi

NEW_VERSION=$1

# Digits and dots, optionally a pre/post/dev suffix (0.2.1, 0.3.0rc1, 0.3.0.post1).
case "$NEW_VERSION" in
    *[!0-9A-Za-z.]* | "" | [!0-9]*)
        echo "❌ Invalid version: $NEW_VERSION (expected something like 0.2.2)"
        exit 1
        ;;
esac

echo "📝 Updating version to $NEW_VERSION..."
# Anchored: only the [project] version line, not any other 'version = "..."'.
sed -i "s/^version = \".*\"/version = \"$NEW_VERSION\"/" pyproject.toml

echo "🏗️ Building package..."
source venv/bin/activate
# Start from an empty dist/ so only this version is uploaded.
rm -rf dist
python -m build
twine check dist/*

echo "📦 Uploading to PyPI..."
twine upload dist/*

echo "✅ Package updated successfully!"
echo "📋 Next steps:"
echo "   - git add ."
echo "   - git commit -m \"🚀 Release v$NEW_VERSION\""
echo "   - git push origin main"
