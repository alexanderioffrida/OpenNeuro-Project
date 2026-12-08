using System;
using System.IO;
using NUnit.Framework;
using OpenNeuro.Core.Room;

namespace OpenNeuro.UnityTests.Room
{
    public class RoomInfoTests
    {
        internal static string Fixture(string name)
        {
            return File.ReadAllText(Path.Combine(TestContext.CurrentContext.TestDirectory, "fixtures", "room", name));
        }

        [Test]
        public void ParsesEveryFieldAndIgnoresUnknownKeys()
        {
            var room = RoomInfo.Parse(Fixture("room_ok.json"));
            Assert.That(room.CeilingM, Is.EqualTo(2.61));
            Assert.That(room.CeilingFound, Is.True);
            Assert.That(room.ScaledFrom, Is.EqualTo("ceiling"));
            Assert.That(room.CheckDeskHeightM, Is.EqualTo(0.74));
            Assert.That(room.CheckCeilingHeightM, Is.EqualTo(2.61));
            Assert.That(room.SizeM, Is.EqualTo(new[] { 4.0, 2.6, 3.0 }));
            Assert.That(room.Warnings, Is.Empty);
            var desk = room.Desk;
            Assert.That(desk, Is.Not.Null);
            Assert.That(desk.HeightM, Is.EqualTo(0.74));
            Assert.That(desk.CenterM, Is.EqualTo(new[] { 0.8, 0.74, -1.2 }));
            Assert.That(desk.SizeM, Is.EqualTo(new[] { 1.4, 0.7 }));
            Assert.That(desk.YawDeg, Is.EqualTo(12.0));
            Assert.That(desk.AreaM2, Is.EqualTo(0.95));
        }

        [Test]
        public void NoDeskNoCeilingNoCheck()
        {
            var room = RoomInfo.Parse(Fixture("room_no_desk.json"));
            Assert.That(room.Desk, Is.Null);
            Assert.That(room.CeilingM, Is.Null);
            Assert.That(room.CeilingFound, Is.False);
            Assert.That(room.ScaledFrom, Is.EqualTo("desk"));
            Assert.That(room.CheckDeskHeightM, Is.Null);
            Assert.That(room.CheckCeilingHeightM, Is.Null);
            Assert.That(room.Warnings, Is.Not.Null.And.Empty);
            Assert.That(RoomFrame.Anchor(room), Is.Null);
            Assert.That(RoomFrame.ScaleWarnings(room), Is.Empty);
        }

        [Test]
        public void BadDeskCentreNamesTheField()
        {
            var e = Assert.Throws<FormatException>(() => RoomInfo.Parse(Fixture("room_bad.json")));
            StringAssert.Contains("desk.center_m", e.Message);
        }

        [Test]
        public void AcceptsIntegersWhereDoublesAreExpected()
        {
            var room = RoomInfo.Parse("{\"ceiling_m\": 3, \"scaled_from\": \"ceiling\", \"size_m\": [4, 3, 5], "
                + "\"desk\": {\"height_m\": 1, \"center_m\": [0, 1, -2], \"size_m\": [2, 1], \"yaw_deg\": 90, \"area_m2\": 2}}");
            Assert.That(room.CeilingM, Is.EqualTo(3.0));
            Assert.That(room.SizeM, Is.EqualTo(new[] { 4.0, 3.0, 5.0 }));
            Assert.That(room.Desk.CenterM, Is.EqualTo(new[] { 0.0, 1.0, -2.0 }));
            Assert.That(room.Desk.YawDeg, Is.EqualTo(90.0));
        }

        [Test]
        public void MissingDeskKeyAndWarningsAndSizeAreFine()
        {
            var room = RoomInfo.Parse("{\"ceiling_m\": 2.5, \"ceiling_found\": true, \"scaled_from\": \"ceiling\"}");
            Assert.That(room.Desk, Is.Null);
            Assert.That(room.SizeM, Is.Null);
            Assert.That(room.Warnings, Is.Not.Null.And.Empty);
        }

        [Test]
        public void NullCheckValueIsNull()
        {
            // room_geometry writes {"desk_height_m": null} when it scaled from the ceiling and found no desk
            var room = RoomInfo.Parse("{\"scaled_from\": \"ceiling\", \"desk\": null, \"check\": {\"desk_height_m\": null}}");
            Assert.That(room.CheckDeskHeightM, Is.Null);
        }

        [TestCase("{\"desk\": {\"center_m\": [0, 1, 2], \"size_m\": [1, 1], \"yaw_deg\": 0, \"area_m2\": 1}}", "desk.height_m")]
        [TestCase("{\"desk\": {\"height_m\": 1, \"size_m\": [1, 1], \"yaw_deg\": 0, \"area_m2\": 1}}", "desk.center_m")]
        [TestCase("{\"desk\": {\"height_m\": 1, \"center_m\": [0, 1, 2], \"yaw_deg\": 0, \"area_m2\": 1}}", "desk.size_m")]
        [TestCase("{\"desk\": {\"height_m\": \"1\", \"center_m\": [0, 1, 2], \"size_m\": [1, 1], \"yaw_deg\": 0, \"area_m2\": 1}}", "desk.height_m")]
        [TestCase("{\"desk\": {\"height_m\": 1, \"center_m\": [0, \"a\", 2], \"size_m\": [1, 1], \"yaw_deg\": 0, \"area_m2\": 1}}", "desk.center_m")]
        [TestCase("{\"desk\": {\"height_m\": 1, \"center_m\": [0, 1, 2], \"size_m\": [1, 1, 1], \"yaw_deg\": 0, \"area_m2\": 1}}", "desk.size_m")]
        [TestCase("{\"ceiling_m\": \"high\"}", "ceiling_m")]
        [TestCase("{\"size_m\": [1, 2]}", "size_m")]
        [TestCase("{\"warnings\": [1]}", "warnings")]
        [TestCase("[]", "object")]
        [TestCase("{", "invalid JSON")]
        public void BadDataNamesTheField(string json, string field)
        {
            var e = Assert.Throws<FormatException>(() => RoomInfo.Parse(json));
            StringAssert.Contains(field, e.Message);
        }

        [Test]
        public void NullJsonIsAFormatException()
        {
            Assert.Throws<FormatException>(() => RoomInfo.Parse(null));
        }
    }
}
