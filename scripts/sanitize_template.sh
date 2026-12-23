#!/bin/bash
# Template for sanitizing company-specific references
#
# INSTRUCTIONS:
# 1. Copy this file to sanitize_for_public.sh
# 2. Edit the sed patterns below with your actual company-specific terms
# 3. Run the sanitization script before public release
#
# NOTE: sanitize_for_public.sh is in .gitignore to avoid exposing
# your company-specific identifiers

set -e

echo "=========================================="
echo "Codebase Sanitization Script"
echo "=========================================="
echo ""
echo "⚠️  WARNING: This will modify files in place!"
echo "   Make sure you have committed your changes first."
echo ""
read -p "Continue? (y/N): " confirm

if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Creating backup..."
backup_dir="../genie_test_backup_$(date +%Y%m%d_%H%M%S)"
cp -r . "$backup_dir"
echo "✓ Backup created at: $backup_dir"
echo ""

echo "Sanitizing files..."

# Function to sanitize files
sanitize_files() {
    find . -type f \( -name "*.py" -o -name "*.md" -o -name "*.sh" \) \
        ! -path "./.venv/*" \
        ! -path "./.git/*" \
        ! -path "./memory_db/*" \
        -exec sed -i '' \
        -e 's/YOUR-COMPANY-WORKSPACE-URL-PATTERN/generic-workspace/g' \
        -e 's/your-company-name/company/g' \
        -e 's/your-workspace-a-name/workspace-a/g' \
        -e 's/your-workspace-b-name/workspace-b/g' \
        -e 's/your-custom-profile/custom_profile/g' \
        -e 's/your-schema-name/my_schema/g' \
        -e 's/your-database-name/my_database/g' \
        -e 's/your-table-name/analytics_table/g' \
        {} +
}

# TODO: Replace the patterns above with your actual company-specific terms
# Example:
# -e 's/acme-corp/company/g' \
# -e 's/prod-workspace/workspace-a/g' \

sanitize_files

echo "✓ Company-specific references replaced"

# Replace specific hardcoded IDs if any
echo "Sanitizing test IDs..."
# Add your patterns here, e.g.:
# sed -i '' 's/01f14ea1-xxxx-xxxx-xxxx-xxxxxxxxxxxx/01234567-8901-2345-6789-012345678901/g' \
#     tests/your_test_file.py

echo "✓ Test IDs replaced"

echo ""
echo "=========================================="
echo "Sanitization Complete!"
echo "=========================================="
echo ""
echo "Summary of changes:"
echo "  - Company-specific terms → generic placeholders"
echo "  - Workspace names → 'workspace-a', 'workspace-b'"
echo "  - Profile names → 'custom_profile'"
echo "  - Database/table names → generic names"
echo ""
echo "Next steps:"
echo "  1. Review changes: git diff"
echo "  2. Test the application still works"
echo "  3. Commit sanitized version"
echo ""
echo "To restore from backup:"
echo "  rm -rf ./* && cp -r $backup_dir/* ."
echo ""
