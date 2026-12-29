package com.pennywiseai.tracker.domain.category

import org.junit.Assert.assertEquals
import org.junit.Test

class CategoryTaxonomyResolverTest {

    private val expenseCategories = listOf(
        "Food & Dining",
        "Groceries",
        "Transportation",
        "Utilities",
        "Mobile",
        "Entertainment",
        "Healthcare",
        "Shopping",
        "Home",
        "Others"
    )

    @Test
    fun `exact match ignores case`() {
        assertEquals(
            "Food & Dining",
            CategoryTaxonomyResolver.resolveCategory("food & dining", expenseCategories)
        )
    }

    @Test
    fun `punctuation and conjunction normalized match`() {
        assertEquals(
            "Food & Dining",
            CategoryTaxonomyResolver.resolveCategory("Food and Dining", expenseCategories)
        )
    }

    @Test
    fun `synonym drift collapses onto canonical category`() {
        assertEquals("Food & Dining", CategoryTaxonomyResolver.resolveCategory("Restaurant", expenseCategories))
        assertEquals("Food & Dining", CategoryTaxonomyResolver.resolveCategory("Snacks", expenseCategories))
        assertEquals("Transportation", CategoryTaxonomyResolver.resolveCategory("Uber", expenseCategories))
        assertEquals("Transportation", CategoryTaxonomyResolver.resolveCategory("Petrol", expenseCategories))
        assertEquals("Healthcare", CategoryTaxonomyResolver.resolveCategory("Medicine", expenseCategories))
        assertEquals("Home", CategoryTaxonomyResolver.resolveCategory("Fertilizer", expenseCategories))
    }

    @Test
    fun `unknown invented category falls back to Others`() {
        assertEquals(
            "Others",
            CategoryTaxonomyResolver.resolveCategory("Random Stuff XYZ", expenseCategories)
        )
    }

    @Test
    fun `tags snap to existing canonical spellings and strip hash`() {
        val resolved = CategoryTaxonomyResolver.resolveTags(
            rawTags = listOf("#Home", "  self  ", "FERTILIZER", "unknown"),
            existingTags = listOf("home", "self", "fertilizer"),
            allowNewTags = false
        )
        assertEquals(listOf("home", "self", "fertilizer"), resolved)
    }
}
